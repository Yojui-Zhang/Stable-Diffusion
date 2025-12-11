import os
import shutil
import cv2
import torch
import numpy as np
from PIL import Image
from diffusers import (
    StableDiffusionControlNetImg2ImgPipeline,
    ControlNetModel,
    DPMSolverMultistepScheduler,
)

# ===========================
# 0. 基本設定與加速開關
# ===========================
device = "cuda" if torch.cuda.is_available() else "cpu"

# 讓 cuDNN 為卷積操作自動選最快實作（對於固定解析度的大量推論很有用）
torch.backends.cudnn.benchmark = True

SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"
CONTROLNET_MODEL_ID = "lllyasviel/sd-controlnet-canny"


# ===========================
# 1. YOLO 座標解析與還原
# ===========================
def restore_yolo_objects(
    original_pil: Image.Image,
    generated_pil: Image.Image,
    label_path: str,
    target_classes=[4, 5, 6],
) -> Image.Image:
    """
    將 generated_pil 中 YOLO 標註到的區域，用 original_pil 的原始畫面覆蓋回去，
    以避免 Stable Diffusion 把關鍵物件畫壞。
    """
    if not os.path.exists(label_path):
        # 這裡改成只印一次訊息，避免批次處理時洗版，或者設為 pass
        # print(f"提示: 無對應標籤 {label_path}，跳過還原。")
        return generated_pil

    orig_arr = np.array(original_pil)
    gen_arr = np.array(generated_pil)
    h_img, w_img, _ = orig_arr.shape

    with open(label_path, 'r') as f:
        lines = f.readlines()

    found_count = 0
    for line in lines:
        parts = line.strip().split()
        if not parts: continue
        
        cls_id = int(parts[0])
        if cls_id in target_classes:
            found_count += 1
            x_center, y_center = float(parts[1]), float(parts[2])
            w_norm, h_norm = float(parts[3]), float(parts[4])
            
            w_pixel = w_norm * w_img
            h_pixel = h_norm * h_img
            x1 = int((x_center * w_img) - (w_pixel / 2))
            y1 = int((y_center * h_img) - (h_pixel / 2))
            x2 = int((x_center * w_img) + (w_pixel / 2))
            y2 = int((y_center * h_img) + (h_pixel / 2))
            
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            
            gen_arr[y1:y2, x1:x2] = orig_arr[y1:y2, x1:x2]

    if found_count > 0: print(f" - 已還原 {found_count} 個物件")
    return Image.fromarray(gen_arr)

# ===========================
# 1.5 [新增] 檢查是否包含特定類別
# ===========================
def check_contains_class(label_path: str, target_cls: int = 1) -> bool:
    """
    檢查 txt 檔案中是否包含指定的 class id (例如 1 代表車子)
    """
    if not os.path.exists(label_path):
        return False
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if parts and int(parts[0]) == target_cls:
                return True
    return False

# ===========================
# 2. Canny 邊緣圖產生
# ===========================
def get_canny_image(
    image_path: str,
    low_threshold: int = 100,
    high_threshold: int = 200,
):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"無法讀取圖片: {image_path}")

    image_canny = cv2.Canny(image, low_threshold, high_threshold)
    image_canny = image_canny[:, :, None]
    image_canny = np.concatenate([image_canny, image_canny, image_canny], axis=2)

    control_image = Image.fromarray(image_canny)
    original_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return original_image, control_image


# ===========================
# 3. 模型載入（移除 torch.compile）
# ===========================
def load_pipeline():
    print("正在加載模型...")

    dtype = torch.float16 if device == "cuda" else torch.float32

    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_MODEL_ID,
        torch_dtype=dtype,
    )

    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        SD_MODEL_ID,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
    )

    # 使用 DPM-Solver 多步驟 scheduler（收斂快，適合減少步數）
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # 移動到 GPU / CPU
    pipe = pipe.to(device)

    # 嘗試啟用 xFormers 記憶體效率 attention（如果環境有裝）
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("已啟用 xFormers 記憶體效率 attention")
    except Exception as e:
        print(f"xFormers 無法啟用（可忽略）：{e}")

    # ⚠️ 移除 torch.compile，避免觸發 triton / C compiler 問題
    # if hasattr(torch, "compile"):
    #     ...

    print("模型加載完成！")
    return pipe


# 全域共用一個 pipe
pipe = load_pipeline()


# ===========================
# 4. 核心生成函數：批次三個風格一起推
# ===========================
def generate_weather_batch(
    original_image: Image.Image,
    control_image: Image.Image,
    prompts,
    seeds=None,
    strength: float = 0.85,
    num_inference_steps: int = 20,
    guidance_scale: float = 7.5,
):
    """
    針對「同一張原圖」一次生成多個風格。

    - original_image / control_image: PIL Image
    - prompts: List[str]，每個元素一個風格
    - seeds: List[int] or None，控制隨機性
    """
    batch_size = len(prompts)
    if batch_size == 0:
        return []

    # 準備 random generator
    generators = None
    if seeds is not None:
        if len(seeds) != batch_size:
            raise ValueError("seeds 長度必須與 prompts 相同")
        generators = [
            torch.Generator(device=device).manual_seed(int(s)) for s in seeds
        ]

    negative_prompt = (
        "low quality, bad quality, sketches, blurry, distorted, extra fingers"
    )
    negative_prompts = [negative_prompt] * batch_size

    # ✅ 這裡的 strength / guidance_scale / controlnet_conditioning_scale
    #    都維持「單一 float」，符合 single controlnet 要求
    images = pipe(
        prompt=prompts,
        negative_prompt=negative_prompts,
        image=[original_image] * batch_size,
        control_image=[control_image] * batch_size,
        strength=strength,
        num_inference_steps=num_inference_steps,
        generator=generators,
        controlnet_conditioning_scale=1.0,
        guidance_scale=guidance_scale,
    ).images

    return images

def main():
    # --- 路徑設定 ---
    # INPUT_DIR = "../Dataset/acc_dataset/images"
    # LABEL_DIR = "../Dataset/acc_dataset/labels"
    # OUTPUT_ROOT = "output/acc_dataset-Stable_Diffusion-enhance"

    INPUT_DIR = "./datasets/images"  # 來源圖片
    LABEL_DIR = "./datasets/labels"  # 來源標籤
    OUTPUT_ROOT = "output/test"

    OUT_IMG_DIR = os.path.join(OUTPUT_ROOT, "images")
    OUT_LBL_DIR = os.path.join(OUTPUT_ROOT, "labels")
    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUT_LBL_DIR, exist_ok=True)

    # --- 定義基礎場景 ---
    base_scenarios = [
        ("rainy", "cinematic photo, heavy rainstorm at night, wet roads, reflections, dramatic lightning, dark atmosphere, high contrast", 42),
        ("golden", "cinematic photo, golden hour sunset, warm volumetric lighting, long shadows, bright lens flare, highly detailed", 123),
        ("sun", "cinematic photo, high noon, clear sky, hard direct sunlight, bright exposure, short distinct shadows, highly detailed", 999),
    ]

    all_files = os.listdir(INPUT_DIR)
    image_files = [f for f in all_files if os.path.splitext(f)[1].lower() in VALID_EXTS]
    total_imgs = len(image_files)
    print(f"共發現 {total_imgs} 張圖片，開始處理...")

    # 預先拆解出 style_names 和 seeds，因為它們是不變的
    style_names = [s[0] for s in base_scenarios]
    base_prompts = [s[1] for s in base_scenarios]
    seeds = [s[2] for s in base_scenarios]

    for idx, filename in enumerate(image_files):
        name_only, ext = os.path.splitext(filename)
        img_path_full = os.path.join(INPUT_DIR, filename)
        label_path_full = os.path.join(LABEL_DIR, name_only + ".txt")
        has_label = os.path.exists(label_path_full)

        print(f"[{idx + 1}/{total_imgs}] 處理: {filename}")

        # 1. 讀取圖片
        try:
            original_image, control_image = get_canny_image(img_path_full)
        except Exception as e:
            print(f"  X 讀取錯誤: {e}")
            continue

        # =======================================================
        # [修改關鍵] 動態調整 Prompt
        # =======================================================
        # 複製一份基礎 prompts，以免汙染到下一張圖
        current_prompts = list(base_prompts)
        
        # 檢查這張圖裡面有沒有車 (Class 1)
        if check_contains_class(label_path_full, target_cls=1):
            print("  -> 偵測到車輛 (Class 1)，強化 Prompt 引導...")
            # 在每個 Prompt 後面加上強調詞
            # 這會告訴模型：Canny 抓到的線條中，包含了車子
            current_prompts = [p + ", highly detailed cars on the street, automobiles, realistic vehicles" for p in current_prompts]

        # 2. 生成 (使用調整過的 current_prompts)
        try:
            gen_images = generate_weather_batch(
                original_image=original_image,
                control_image=control_image,
                prompts=current_prompts, # 傳入動態 Prompt
                seeds=seeds,
                strength=0.75,
                num_inference_steps=20,
                guidance_scale=7.5,
            )
        except Exception as e:
            print(f"  X 生成失敗: {e}")
            continue

        # 3. 存檔與還原
        for style_name, gen_img in zip(style_names, gen_images):
            suffix = f"_{style_name}"
            out_img_name = f"{name_only}{suffix}.png"
            out_lbl_name = f"{name_only}{suffix}.txt"

            out_img_path = os.path.join(OUT_IMG_DIR, out_img_name)
            out_lbl_path = os.path.join(OUT_LBL_DIR, out_lbl_name)

            try:
                # 這裡依舊執行還原 (針對 Class 4,5,6)
                # Class 1 不在這裡還原，因為我們希望車子被「重繪」成雨天/晴天的樣子
                final_image = restore_yolo_objects(
                    original_pil=original_image,
                    generated_pil=gen_img,
                    label_path=label_path_full,
                    target_classes=[4, 5, 6], 
                )
                final_image.save(out_img_path)

                if has_label:
                    shutil.copyfile(label_path_full, out_lbl_path)
            except Exception as e:
                print(f"  X 存檔錯誤: {e}")

    print("\n完成！")

if __name__ == "__main__":
    main()