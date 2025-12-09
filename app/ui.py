import gradio as gr
import sys
import os
import cv2
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from inference.core import DamageInference

inference_engine = DamageInference()

def analyze_damage(ref_img, curr_img):
    if ref_img is None or curr_img is None:
        return None, None, "Please upload both images."
    
    # Save temporarily (Inference engine expects paths, but we can modify it to accept arrays. 
    # For now, let's modify inference engine or save to temp)
    # Actually, let's modify the inference engine call to accept arrays if possible, 
    # but our current implementation expects paths. So we save.
    
    os.makedirs("temp_gradio", exist_ok=True)
    ref_path = "temp_gradio/ref.jpg"
    curr_path = "temp_gradio/curr.jpg"
    
    # Convert RGB to BGR for OpenCV saving
    cv2.imwrite(ref_path, cv2.cvtColor(ref_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(curr_path, cv2.cvtColor(curr_img, cv2.COLOR_RGB2BGR))
    
    annotated, heatmap, results = inference_engine.process(ref_path, curr_path, "temp_gradio/output")
    
    # Convert back to RGB for Gradio
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    return annotated, heatmap, results

with gr.Blocks(title="Car Damage Detection System") as demo:
    gr.Markdown("# 🚗 Car Damage Detection AI System")
    gr.Markdown("Upload a Reference (Before) image and a Current (After) image to detect new damages.")
    
    with gr.Row():
        with gr.Column():
            ref_input = gr.Image(label="Reference Image (Before)")
            curr_input = gr.Image(label="Current Image (After)")
            submit_btn = gr.Button("Analyze Damage", variant="primary")
        
        with gr.Column():
            annotated_output = gr.Image(label="Detected Damage")
            heatmap_output = gr.Image(label="Damage Heatmap")
            json_output = gr.JSON(label="Detailed Report")
            
    submit_btn.click(
        fn=analyze_damage,
        inputs=[ref_input, curr_input],
        outputs=[annotated_output, heatmap_output, json_output]
    )

if __name__ == "__main__":
    demo.launch()
