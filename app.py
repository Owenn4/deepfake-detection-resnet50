"""
app.py
Interactive Web Demo for AI-Powered Deepfake Detection (ResNet50 Baseline).
Fulfills Objective (4) of the project proposal:
"Provide a simple web demo where users can upload a photo or video and see the predicted label and confidence."
"""

from pathlib import Path
import sys
import gradio as gr
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import VideoInferenceEngine
from src.model import build_model

# Locate best weights (prioritizes Stage-2 multi-domain weights if present)
WEIGHTS_CANDIDATES = [
    Path("weights/deepfake_resnet50_multidomain_best.pt"),
    Path("deepfake_resnet50_multidomain_best.pt"),
    Path("weights/deepfake_resnet50_best.pt"),
    Path("weights/deepfake_resnet50_final.pt"),
    Path("deepfake_resnet50_best.pt"),
    Path("deepfake_resnet50_final.pt"),
]

weights_path = None
for p in WEIGHTS_CANDIDATES:
    if p.exists():
        weights_path = p
        break

if weights_path is None:
    raise FileNotFoundError("Could not find trained model weights (.pt).")

print(f"Loading DeepfakeResNet50 model from: {weights_path}...")
model = build_model(pretrained=False, checkpoint_path=str(weights_path), device="cpu")
engine = VideoInferenceEngine(model=model, device="cpu", num_frames=20)
print("Web Demo Engine Ready!")


def analyze_image(img, crop_mode="Full Portrait (Recommended for Headshots)"):
    if img is None:
        return "No image provided.", None, None

    use_crop = (crop_mode != "Full Portrait (Recommended for Headshots)")
    result = engine.predict_image(img, crop_face=use_crop)
    label = result["label"]
    conf = result["confidence_pct"]
    fake_prob = result["fake_probability"]

    # Styled verdict markdown
    color = "#e53e3e" if label == "FAKE" else "#38a169"
    badge = f"""
    <div style="background-color: {color}; color: white; padding: 18px 24px; border-radius: 12px; text-align: center; font-size: 24px; font-weight: bold; margin-bottom: 12px;">
        {label} — {conf:.1f}% Confidence
    </div>
    """

    summary_text = (
        f"**Forensic Classification:** `{label}`\n\n"
        f"* **Winning Confidence:** `{conf:.2f}%`\n"
        f"* **Raw Fake Probability:** `{fake_prob:.4f}` *(Values > 0.50 indicate manipulation)*\n"
        f"* **Cropping Mode Used:** `{crop_mode}`\n"
        f"* **Architecture:** ResNet50 Transfer Learning\n"
    )

    return badge, summary_text, result["cropped_image"]


def analyze_video(video_path, focus_mode="Full Video (Auto - Largest Face)", progress=gr.Progress()):
    if video_path is None:
        return "No video provided.", None, []

    if "Top Split" in focus_mode:
        focus_region = "top"
    elif "Bottom Split" in focus_mode:
        focus_region = "bottom"
    else:
        focus_region = "all"

    progress(0.1, desc=f"Sampling 20 frames across video (focus={focus_region})...")
    result = engine.predict_video(video_path, focus_region=focus_region)
    progress(0.9, desc="Aggregating majority votes...")

    verdict = result["verdict"]
    conf = result["confidence_pct"]
    votes = result["votes"]

    color = "#e53e3e" if verdict == "FAKE" else "#38a169"
    badge = f"""
    <div style="background-color: {color}; color: white; padding: 18px 24px; border-radius: 12px; text-align: center; font-size: 24px; font-weight: bold; margin-bottom: 12px;">
        {verdict} — {conf:.1f}% Confidence
    </div>
    """

    breakdown = (
        f"**Video Decision (Majority Voting):** `{verdict}`\n\n"
        f"* **Focus Region:** `{focus_mode}`\n"
        f"* **Video Confidence:** `{conf:.2f}%` *(Average of winning-class frames)*\n"
        f"* **Voting Ratio:** `{votes['fake_votes']}/{votes['total_frames']} FAKE` vs `{votes['real_votes']}/{votes['total_frames']} REAL`\n"
        f"* **Sampled Frames:** `{votes['total_frames']} evenly spaced facial frames`\n"
    )

    # Format gallery of frames with individual labels
    gallery_items = []
    for f_res, face_img in zip(result["frame_details"], result["cropped_faces"]):
        f_label = f_res["label"]
        f_conf = f_res["confidence"] * 100.0
        caption = f"Frame {f_res['frame_index'] + 1}: {f_label} ({f_conf:.1f}%)"
        gallery_items.append((face_img, caption))

    return badge, breakdown, gallery_items


# Build Custom Gradio Interface
theme = gr.themes.Soft(primary_hue="blue", secondary_hue="gray")

with gr.Blocks(title="AI Deepfake Forensics Detector", theme=theme) as demo:
    gr.Markdown("""
    # 🧠 AI-Powered Deepfake Forensics
    ### Image & Video Authenticity Verification (ResNet50 Baseline)
    
    *Based on: **"Image Forensics Real vs Fake Image (DeepFake) Classification based on Convolutional Neural Network"***
    """)

    with gr.Tabs():
        # --- TAB 1: Image Forensics ---
        with gr.TabItem("🖼️ Single Image Forensics"):
            gr.Markdown("Upload a single face photo (profile picture, portrait) to detect GAN, diffusion, or manipulation artifacts.")
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="pil", label="Upload Image (Face Photo)")
                    crop_mode = gr.Radio(
                        choices=["Full Portrait (Recommended for Headshots)", "Tight Face Crop (Best if photo has wide background)"],
                        value="Full Portrait (Recommended for Headshots)",
                        label="Forensic Inspection Scope",
                        info="StyleGAN/Diffusion artifacts live in the hair, ears, and background boundary. Use Full Portrait for headshots."
                    )
                    btn_img = gr.Button("Analyze Image", variant="primary")
                with gr.Column(scale=1):
                    img_badge = gr.HTML(label="Verdict")
                    img_details = gr.Markdown(label="Details")
                    img_face = gr.Image(label="Inspected Image Region", type="pil")

            btn_img.click(
                fn=analyze_image,
                inputs=[img_input, crop_mode],
                outputs=[img_badge, img_details, img_face],
            )

            gr.Examples(
                examples=[
                    ["sample_images/ai_generated_fake_face.jpg", "Full Portrait (Recommended for Headshots)"],
                    ["sample_images/authentic_real_photo.jpg", "Full Portrait (Recommended for Headshots)"],
                ],
                inputs=[img_input, crop_mode],
                label="💡 Try Sample Images"
            )

        # --- TAB 2: Video Forensics ---
        with gr.TabItem("🎥 Video Forensics (20-Frame Majority Vote)"):
            gr.Markdown("Upload a short video (5–15 sec MP4 / Reels / TikTok). The engine extracts **20 facial frames evenly across the duration**, classifies each frame, and aggregates via **majority voting**.")
            with gr.Row():
                with gr.Column(scale=1):
                    vid_input = gr.Video(label="Upload Video (MP4, MOV, AVI)")
                    vid_focus = gr.Radio(
                        choices=[
                            "Full Video (Auto - Largest Face)",
                            "Top Split (Focus on Upper Face / Comparison Top)",
                            "Bottom Split (Focus on Lower Face / Comparison Bottom)",
                        ],
                        value="Full Video (Auto - Largest Face)",
                        label="Video Region Focus (Split-Screen / Comparison)",
                        info="Select 'Top Split' if analyzing comparison videos/duets where the fake subject is at the top."
                    )
                    btn_vid = gr.Button("Analyze Video", variant="primary")
                with gr.Column(scale=1):
                    vid_badge = gr.HTML(label="Verdict")
                    vid_details = gr.Markdown(label="Voting Details")

            gr.Examples(
                examples=[
                    ["sample_videos/celebdf_deepfake_sample.mp4", "Full Video (Auto - Largest Face)"],
                    ["sample_videos/synthetic_face_deepfake.mp4", "Full Video (Auto - Largest Face)"],
                    ["sample_videos/ai_deepfake_motion_clip.mp4", "Full Video (Auto - Largest Face)"],
                    ["sample_videos/celebdf_real_sample.mp4", "Full Video (Auto - Largest Face)"],
                ],
                inputs=[vid_input, vid_focus],
                label="💡 Try Sample Videos"
            )

            gr.Markdown("### 📸 Sampled Facial Frames & Individual Per-Frame Votes")
            vid_gallery = gr.Gallery(
                label="Extracted Frames (20 frames)",
                columns=5,
                rows=4,
                object_fit="contain",
                height="auto",
            )

            btn_vid.click(
                fn=analyze_video,
                inputs=[vid_input, vid_focus],
                outputs=[vid_badge, vid_details, vid_gallery],
            )

    gr.Markdown("""
    ---
    *Model: Multi-Domain Fine-Tuned ResNet50 (StyleGAN + Celeb-DF v2 Face Swap + Lip-Sync + SDXL Diffusion).*
    """)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
