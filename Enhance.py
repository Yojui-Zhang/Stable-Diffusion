import cv2
import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, StableDiffusionControlNetImg2ImgPipeline, ControlNetModel, UniPCMultistepScheduler
import os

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
    INPUT_DIR = "datasets/images"       # 你的圖片資料夾
    LABEL_DIR = "datasets/labels"       # 你的標籤資料夾 (YOLO txt)
    OUTPUT_DIR = "outputs"              # 輸出的資料夾
    
    # 支援的圖片格式
    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    # 確保輸出資料夾存在
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"已建立輸出資料夾: {OUTPUT_DIR}")

    # --- 定義你想跑的場景 (Prompt List) ---
    # 格式: ("場景代號", "Prompt內容", 種子碼)
    scenarios = [
        ("rainy", "cinematic photo, heavy rainstorm at night, wet street reflections, dramatic lightning, dark atmosphere, high contrast", 42),
        ("golden", "cinematic photo, golden hour sunset, warm volumetric lighting, long shadows, bright lens flare, highly detailed", 123),
        ("sunny", "cinematic photo, high noon, midday sun, clear sunny sky, harsh direct sunlight, bright exposure, short distinct shadows", 999)
    ]

    # --- 讀取所有圖片並迴圈處理 ---
    # 列出所有檔案
    all_files = os.listdir(INPUT_DIR)
    # 過濾出圖片
    image_files = [f for f in all_files if os.path.splitext(f)[1].lower() in VALID_EXTS]
    
    total_imgs = len(image_files)
    print(f"找到 {total_imgs} 張圖片，準備開始處理...")

    for idx, filename in enumerate(image_files):
        # 取得純檔名 (不含副檔名)，例如 "image_01"
        name_only = os.path.splitext(filename)[0]
        
        # 1. 組合圖片路徑
        img_path_full = os.path.join(INPUT_DIR, filename)
        
        # 2. 組合 Label 路徑 (假設 Label 檔名跟圖片一樣，只是副檔名是 .txt)
        label_path_full = os.path.join(LABEL_DIR, name_only + ".txt")
        
        print(f"[{idx+1}/{total_imgs}] 正在處理: {filename}")
        
        # 3. 對每張圖片跑過所有設定的場景
        for style_name, prompt_text, seed_val in scenarios:
            # 設定輸出檔名，例如: image_01_rainy.jpg
            out_filename = f"{name_only}_{style_name}.jpg"
            out_path_full = os.path.join(OUTPUT_DIR, out_filename)
            
            try:
                generate_weather_variant(
                    image_path=img_path_full,
                    output_path=out_path_full,
                    prompt=prompt_text,
                    label_path=label_path_full, # 傳入計算好的 label 路徑
                    seed=seed_val,
                    strength=0.75 # 強度統一設定，也可根據場景調整
                )
            except Exception as e:
                print(f"  X 處理 {style_name} 時發生錯誤: {e}")

    print("\n所有批次任務完成！")