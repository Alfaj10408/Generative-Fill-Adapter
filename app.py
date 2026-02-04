
import os
import torch

from pipelines.load_models import load_models
from pipelines.conditioning import build_conditioning
from pipelines.generative_fill import GenerativeFillPipeline
from adapters.attention_adapter import AttentionAdapter, AttentionAdapterController
from utils.image_utils import load_image, load_mask, save_image


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n==============================================")
    print("   Generative Fill Adapter (Demo Pipeline)    ")
    print("==============================================\n")

    # -------------------------------------------------
    # Paths (replace with your own images if desired)
    # -------------------------------------------------
    input_image_path = "data/images/sample.png"
    mask_path = "data/masks/sample_mask.png"
    output_path = "demo_outputs/edited_sample.png"

    os.makedirs("demo_outputs", exist_ok=True)

    # -------------------------------------------------
    # Load image and mask
    # -------------------------------------------------
    image = load_image(input_image_path)
    mask = load_mask(mask_path)

    print("[App] Loaded input image and mask")

    # -------------------------------------------------
    # Load models
    # -------------------------------------------------
    unet, controlnet = load_models(device=device)

    # -------------------------------------------------
    # Setup attention adapters
    # -------------------------------------------------
    attention_controller = AttentionAdapterController()

    # Example adapter injected into attention layers
    adapter = AttentionAdapter(
        hidden_dim=768,
        adapter_dim=128,
        scale=1.0
    ).to(device)

    attention_controller.register_adapter(adapter)

    print("[App] Attention adapter initialized and registered")

    # -------------------------------------------------
    # Build conditioning
    # -------------------------------------------------
    prompt = "Replace the masked region with a futuristic metallic texture"

    conditioning = build_conditioning(
        prompt=prompt,
        mask=mask
    )

    # -------------------------------------------------
    # Run generative fill
    # -------------------------------------------------
    pipeline = GenerativeFillPipeline(
        unet=unet,
        attention_controller=attention_controller,
        num_steps=30,
        device=device
    )

    edited_image = pipeline.generate(
        image=image,
        conditioning=conditioning
    )

    # -------------------------------------------------
    # Save output
    # -------------------------------------------------
    save_image(edited_image, output_path)

    print("\n✅ Generative fill completed successfully")
    print(f"🖼️  Edited image saved at: {output_path}\n")


if __name__ == "__main__":
    main()