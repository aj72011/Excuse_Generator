import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# Use this CPU-compatible model
model_id = "microsoft/phi-1_5"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

from deep_translator import GoogleTranslator

def generate_excuse(situation):
    try:
        situation_en = GoogleTranslator(source='auto', target='en').translate(situation)
    except:
        situation_en = situation  # fallback

    prompt = f"Write a believable excuse for: {situation_en}\nExcuse:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,            
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    import re
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)


    if "Excuse:" in decoded:
        excuse = decoded.split("Excuse:")[-1].strip()
    else:
        excuse = decoded.strip()

    excuse = re.split(r"[.?!]", excuse)[0].strip() + "."

    return excuse

gr.Interface(
    fn=generate_excuse,
    inputs=gr.Textbox(label="Your situation", lines=2, placeholder="e.g. I don't want to attend class tomorrow"),
    outputs=gr.Textbox(label="Generated Excuse", lines=3),
    title="Excuse Generator (Fast & Accurate)",
    description="Enter a situation and get a realistic excuse in under 1 minute."
).launch(
    inbrowser=True,
    share=False,
    show_error=True
)
