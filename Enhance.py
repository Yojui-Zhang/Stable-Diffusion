import os
import shutil
import cv2
import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, StableDiffusionControlNetImg2ImgPipeline, ControlNetModel, UniPCMultistepScheduler


# ===========================
# 功能：YOLO 座標解析與還原 (保持不變)
# ===========================
def restore_yolo_objects(original_pil, generated_pil, label_path, target_classes=[4, 5, 6]):
    # ... (這部分邏輯完全不用動，維持你原本寫的即可) ...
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

    # if found_count > 0: print(f" - 已還原 {found_count} 個物件")
    return Image.fromarray(gen_arr)

# ===========================
# 1. 設定與模型載入 (保持不變)
# ===========================
device = "cuda" if torch.cuda.is_available() else "cpu"
SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"
CONTROLNET_MODEL_ID = "lllyasviel/sd-controlnet-canny"

def get_canny_image(image_path, low_threshold=100, high_threshold=200):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"無法讀取圖片: {image_path}")
    image_canny = cv2.Canny(image, low_threshold, high_threshold)
    image_canny = image_canny[:, :, None]
    image_canny = np.concatenate([image_canny, image_canny, image_canny], axis=2)
    control_image = Image.fromarray(image_canny)
    original_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return original_image, control_image

print("正在加載模型...")
controlnet = ControlNetModel.from_pretrained(CONTROLNET_MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(SD_MODEL_ID, controlnet=controlnet, torch_dtype=torch.float16 if device == "cuda" else torch.float32, safety_checker=None).to(device)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
print("模型加載完成！")

# ===========================
# 4. 核心生成函數 (微調參數接收)
# ===========================

def generate_weather_variant(image_path, output_path, prompt, label_path, seed=None, strength=0.85):
    """
    修改點：新增 label_path 參數，直接接收外部傳入的 txt 路徑
    """
    # print(f"處理中: {os.path.basename(image_path)} -> {prompt[:10]}...")
    
    original_image, control_image = get_canny_image(image_path)
    
    generator = None
    if seed is not None:
        generator = torch.manual_seed(seed)

    negative_prompt = "low quality, bad quality, sketches, blurry, distorted, extra fingers"

    result_image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=original_image,
        control_image=control_image,
        strength=strength, 
        num_inference_steps=25,
        generator=generator,
        controlnet_conditioning_scale=1.0, 
        guidance_scale=7.5,
    ).images[0]

    # 直接使用傳入的 label_path
    final_image = restore_yolo_objects(
        original_pil=original_image, 
        generated_pil=result_image, 
        label_path=label_path, # 使用傳入的路徑
        target_classes=[4, 5, 6]
    )

    final_image.save(output_path)
    # print(f"已保存: {output_path}")

# ===========================
# 5. 主執行區 (大幅修改：批次處理)
# ===========================
if __name__ == "__main__":
    # --- 設定資料夾路徑 ---
    INPUT_DIR = "datasets/images"       # 來源圖片
    LABEL_DIR = "datasets/labels"       # 來源標籤
    OUTPUT_ROOT = "output"              # 輸出根目錄 (修改變數名稱以示區別)
    
    # 定義輸出子目錄
    OUT_IMG_DIR = os.path.join(OUTPUT_ROOT, "images")
    OUT_LBL_DIR = os.path.join(OUTPUT_ROOT, "labels")

    # 支援的圖片格式
    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    # --- 1. 建立資料夾結構 ---
    #這會自動建立 output/images 和 output/labels，如果已存在則不會報錯
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUT_LBL_DIR, exist_ok=True)
    print(f"輸出目錄已準備: \n  - {OUT_IMG_DIR}\n  - {OUT_LBL_DIR}")

    # --- 定義場景 (Prompt List) ---
    scenarios = [
        ("rainy", "cinematic photo, heavy rainstorm at night, wet street reflections, dramatic lightning, dark atmosphere, high contrast", 42),
        ("golden", "cinematic photo, golden hour sunset, warm volumetric lighting, long shadows, bright lens flare, highly detailed", 123),
        ("sun", "cinematic photo, high noon, midday sun, clear sunny sky, harsh direct sunlight, bright exposure, short distinct shadows", 999)
    ]

    # --- 讀取並處理 ---
    all_files = os.listdir(INPUT_DIR)
    image_files = [f for f in all_files if os.path.splitext(f)[1].lower() in VALID_EXTS]
    
    total_imgs = len(image_files)
    print(f"找到 {total_imgs} 張圖片，開始批次增強...")

    for idx, filename in enumerate(image_files):
        name_only = os.path.splitext(filename)[0]
        
        # 來源路徑
        img_path_full = os.path.join(INPUT_DIR, filename)
        label_path_full = os.path.join(LABEL_DIR, name_only + ".txt")
        
        # 檢查該圖片是否有對應的 txt (如果沒有 txt，等一下就不複製)
        has_label = os.path.exists(label_path_full)

        print(f"[{idx+1}/{total_imgs}] 處理中: {filename}")
        
        for style_name, prompt_text, seed_val in scenarios:
            # --- 設定輸出的檔名 ---
            # 檔名格式: 原名_風格.png / 原名_風格.txt
            suffix = f"_{style_name}"
            out_img_name = f"{name_only}{suffix}.png"  # 你指定要 png
            out_lbl_name = f"{name_only}{suffix}.txt"
            
            # --- 設定輸出的完整路徑 ---
            out_img_path = os.path.join(OUT_IMG_DIR, out_img_name)
            out_lbl_path = os.path.join(OUT_LBL_DIR, out_lbl_name)
            
            try:
                # 1. 生成圖片 (存到 output/images/xxx.png)
                generate_weather_variant(
                    image_path=img_path_full,
                    output_path=out_img_path,
                    prompt=prompt_text,
                    label_path=label_path_full, 
                    seed=seed_val,
                    strength=0.75 
                )
                
                # 2. 複製標籤 (存到 output/labels/xxx.txt)
                # 只有在圖片生成成功，且原標籤存在時才複製
                if has_label:
                    shutil.copyfile(label_path_full, out_lbl_path)
                    # print(f"   -> Label copied: {out_lbl_name}")
                
            except Exception as e:
                print(f"  X 錯誤 ({style_name}): {e}")

    print("\n所有任務完成！資料已分流至 output/images 與 output/labels。")