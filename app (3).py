import os
import torch
import gradio as gr
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"
LORA_WEIGHTS_PATH = "./finetuned_model"  # Path to LoRA weights from HuggingFace

SYSTEM_PROMPT = (
    "You are an expert document parser. "
    "Convert the given document image into clean, structured Markdown. "
    "Preserve headings, tables, equations, lists, and formatting accurately."
)

INSTRUCTION_PROMPTS = {
    "standard": (
        "Please convert this document image into structured Markdown format. "
        "Include all text, headings, tables, lists, and mathematical equations."
    ),
    "detailed": (
        "Carefully analyze this document image. Extract ALL content: "
        "section headings (use #, ##, ###), body text, bullet lists, "
        "numbered lists, tables (use Markdown table syntax), "
        "equations (wrap in $...$), and captions. Output clean Markdown."
    ),
    "minimal": (
        "Convert this document image to Markdown."
    )
}

# ═══════════════════════════════════════════════════════════════════════════════
# Model Loading
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def load_model():
    """Load base model and apply LoRA adapters for inference."""
    logger.info(f"Loading processor from {MODEL_NAME}...")
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
        trust_remote_code=True
    )
    
    logger.info(f"Loading base model {MODEL_NAME}...")
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    # Load LoRA weights if available
    if Path(LORA_WEIGHTS_PATH).exists():
        logger.info(f"Loading LoRA weights from {LORA_WEIGHTS_PATH}...")
        model = PeftModel.from_pretrained(
            base_model,
            LORA_WEIGHTS_PATH,
            is_trainable=False
        )
    else:
        logger.warning(f"LoRA weights not found at {LORA_WEIGHTS_PATH}. Using base model.")
        model = base_model
    
    model.eval()
    logger.info("✅ Model loaded successfully!")
    
    return model, processor


# ═══════════════════════════════════════════════════════════════════════════════
# Inference Function
# ═══════════════════════════════════════════════════════════════════════════════

def generate_markdown(model, processor, image, prompt_style="standard", max_new_tokens=512):
    """
    Generate Markdown from a document image.
    
    Args:
        model: Fine-tuned Qwen2-VL model with LoRA adapters
        processor: Qwen2 processor for tokenization
        image: PIL Image object (RGB)
        prompt_style: 'standard' | 'detailed' | 'minimal'
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        Generated markdown string
    """
    
    # Ensure image is RGB and resized
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize((512, 512), Image.LANCZOS)
    
    # Build messages in ChatML format
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": INSTRUCTION_PROMPTS.get(prompt_style, INSTRUCTION_PROMPTS["standard"])}
            ]
        }
    ]
    
    # Apply chat template
    text = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # Process inputs
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None
        )
    
    # Decode only newly generated tokens (skip prompt)
    new_tokens = output_ids[:, inputs['input_ids'].shape[1]:]
    generated_text = processor.decode(new_tokens[0], skip_special_tokens=True)
    
    return generated_text


# ═══════════════════════════════════════════════════════════════════════════════
# Gradio Interface
# ═══════════════════════════════════════════════════════════════════════════════

def create_gradio_interface(model, processor):
    """Create and return Gradio interface."""
    
    def predict_markdown(image_input, prompt_style):
        """Gradio prediction function."""
        if image_input is None:
            return "⚠️ Please upload a document image."
        
        # Convert numpy array to PIL Image
        if isinstance(image_input, dict):
            image_pil = Image.fromarray(image_input['image']).convert('RGB')
        else:
            image_pil = Image.fromarray(image_input).convert('RGB')
        
        try:
            markdown_output = generate_markdown(
                model, 
                processor, 
                image_pil, 
                prompt_style=prompt_style
            )
            return markdown_output
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return f"❌ Error: {str(e)}"
    
    # Build Gradio interface
    with gr.Blocks(
        title="Document → Markdown | Qwen2-VL QLoRA",
        theme=gr.themes.Soft()
    ) as demo:
        
        gr.Markdown("""
        # 📄 Document-to-Markdown Generator
        **Model**: Qwen2-VL-2B-Instruct · Fine-tuned with QLoRA · Nougat Dataset
        
        Convert document images (PDFs, scans, etc.) into structured Markdown format.
        ---
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="📂 Upload Document Image",
                    type="numpy"
                )
                prompt_style = gr.Radio(
                    choices=["standard", "detailed", "minimal"],
                    value="standard",
                    label="Prompt Style",
                    info="Detailed = most complete | Standard = balanced | Minimal = fastest"
                )
                submit_btn = gr.Button(
                    "⚡ Generate Markdown",
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column(scale=1):
                output_text = gr.Textbox(
                    label="Generated Markdown (Raw)",
                    lines=20,
                    show_copy_button=True
                )
                output_md = gr.Markdown(label="Rendered Preview")
        
        # Connect interface
        submit_btn.click(
            fn=predict_markdown,
            inputs=[image_input, prompt_style],
            outputs=[output_text]
        )
        
        # Auto-render markdown preview
        output_text.change(
            fn=lambda x: x if x and not x.startswith("❌") else "",
            inputs=output_text,
            outputs=output_md
        )
        
        gr.Examples(
            examples=[
                ["./example_doc.jpg", "standard"],
                ["./example_doc.jpg", "detailed"],
            ],
            inputs=[image_input, prompt_style],
            outputs=[output_text],
            label="Example Usage"
        )
    
    return demo


# ═══════════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logger.info("=" * 70)
    logger.info("Document-to-Markdown Converter | Qwen2-VL QLoRA")
    logger.info("=" * 70)
    
    # Load model and processor
    model, processor = load_model()
    
    # Create Gradio interface
    logger.info("Building Gradio interface...")
    demo = create_gradio_interface(model, processor)
    
    # Launch app
    logger.info("Launching Gradio app...")
    demo.launch(
        share=True,
        debug=False,
        server_name="0.0.0.0",
        server_port=7860
    )
