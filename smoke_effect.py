import cv2
import numpy as np
import torch
import imageio
from ultralytics import YOLO
from tqdm import tqdm
import os
import random

def main():
    input_video = "video.mp4"       
    output_video = "random_snap.mp4" 

    if not os.path.exists(input_video):
        print(f"Error: Place '{input_video}' in this directory.")
        return

    # 1. Setup Apple Silicon & AI
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"🚀 Initializing AI on {device.upper()} and Dust Physics Engine...")
    model = YOLO("yolov8s-seg.pt")

    cap = cv2.VideoCapture(input_video)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Effect Timing
    dissolve_duration = int(fps * 4.0)
    lingering_duration = int(fps * 1.5)
    start_frame = max(0, total_frames - dissolve_duration)

    writer = imageio.get_writer(output_video, fps=fps, codec='libx264')

    # 2. Build the perfectly paced Dissolve Map
    print("Generating perfectly equalized organic dissolve maps...")
    X, Y = np.meshgrid(np.arange(width), np.arange(height))
    gradient = (1.0 - (Y / height)) + (1.0 - (X / width)) * 0.4
    
    noise = np.random.rand(height, width).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (101, 101), 0)
    raw_map = gradient + noise * 1.5

    flat_map = raw_map.flatten()
    sorted_idx = np.argsort(flat_map)
    perfect_map = np.empty_like(flat_map)
    perfect_map[sorted_idx] = np.linspace(0, 1, len(flat_map))
    dissolve_map = perfect_map.reshape((height, width))

    particles = []
    last_bg_frame = None  

    print(f"Processing {total_frames} base frames...")
    results = model.predict(source=input_video, stream=True, device=device, classes=[0], retina_masks=True, verbose=False)

    for idx, result in enumerate(tqdm(results, total=total_frames)):
        frame_rgb = cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB)
        
        # Get AI Alpha Mask
        alpha = np.zeros(frame_rgb.shape[:2], dtype=np.float32)
        if result.masks is not None:
            mask_tensor = torch.any(result.masks.data, dim=0)
            alpha = (mask_tensor.cpu().numpy() * 255).astype(np.float32)

        erased_mask = np.zeros((height, width), dtype=np.uint8)

        if idx >= start_frame:
            progress = (idx - start_frame) / dissolve_duration
            prev_progress = max(0, (idx - 1 - start_frame) / dissolve_duration)

            # Find newly dissolved pixels
            just_dissolved = (dissolve_map <= progress) & (dissolve_map > prev_progress) & (alpha > 128)
            y_coords, x_coords = np.where(just_dissolved)

            # Spawn Sharp Dust Particles
            sample_size = min(4000, int(len(x_coords) * 0.6)) 
            if sample_size > 0:
                choices = np.random.choice(len(x_coords), sample_size, replace=False)
                for c in choices:
                    px, py = x_coords[c], y_coords[c]
                    r_val, g_val, b_val = frame_rgb[py, px]
                    
                    # Target dead ash color
                    ash_shade = random.uniform(40, 80)
                    ash_target = [ash_shade, ash_shade, ash_shade]

                    particles.append({
                        'x': float(px),
                        'y': float(py),
                        # RANDOM SCATTER: Shoots out in literally any direction
                        'vx': random.uniform(-15.0, 15.0),     
                        'vy': random.uniform(-15.0, 15.0),    
                        'color': [r_val, g_val, b_val],
                        'target': ash_target,
                        'life': 1.0,
                        'decay': random.uniform(0.015, 0.04), 
                        'size': random.uniform(1.0, 3.0)  # Tiny, sharp dust specs
                    })

            # Track completely dissolved areas for inpainting
            erased_mask = ((dissolve_map <= progress) & (alpha > 128)).astype(np.uint8) * 255

        # 3. Dynamic Background Inpainting
        if np.any(erased_mask):
            bg_frame = cv2.inpaint(frame_rgb, erased_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        else:
            bg_frame = frame_rgb.copy()
            
        last_bg_frame = bg_frame.astype(np.float32)

        # 4. Process Physics
        out_rgb = process_and_draw_dust(particles, last_bg_frame, height, width)
        writer.append_data(out_rgb.clip(0, 255).astype(np.uint8))

    # --- THE EXTRA SECONDS ---
    print(f"Simulating final {lingering_duration} frames of dust scattering...")
    for _ in tqdm(range(lingering_duration)):
        out_rgb = process_and_draw_dust(particles, last_bg_frame, height, width)
        writer.append_data(out_rgb.clip(0, 255).astype(np.uint8))

    cap.release()
    writer.close()
    print(f"\nRandom Snap effect complete! Output saved to: {output_video}")


def process_and_draw_dust(particles, bg_frame, height, width):
    """Handles the sharp omnidirectional physics logic for the dust."""
    particle_canvas = np.zeros((height, width, 4), dtype=np.float32)
    active_particles = []
    
    for p in particles:
        # Zero Gravity / Friction Physics
        # The dust slows down slightly over time to look like it's floating
        p['vx'] *= 0.99
        p['vy'] *= 0.99
        
        p['x'] += p['vx']
        p['y'] += p['vy']
        p['life'] -= p['decay']

        if p['life'] > 0:
            active_particles.append(p)
            
            # Interpolate Color from skin/clothes to ash
            curr_c = [
                p['color'][0] * p['life'] + p['target'][0] * (1 - p['life']),
                p['color'][1] * p['life'] + p['target'][1] * (1 - p['life']),
                p['color'][2] * p['life'] + p['target'][2] * (1 - p['life'])
            ]
            
            px, py = int(p['x']), int(p['y'])
            if 0 <= px < width and 0 <= py < height:
                # Drawing tiny sharp rectangles (pixels) instead of soft circles
                s = int(max(1, p['size']))
                alpha_val = int(255 * p['life']) # Linear fade out
                
                cv2.rectangle(
                    particle_canvas, 
                    (px, py), 
                    (px + s, py + s), 
                    (curr_c[0], curr_c[1], curr_c[2], alpha_val), 
                    -1
                )
    
    particles[:] = active_particles

    # NO BLUR! We keep the particles sharp and gritty so they are highly visible.

    # Composite the Dust over the Inpainted Background
    norm_alpha_p = particle_canvas[:, :, 3] / 255.0
    out_rgb = np.zeros((height, width, 3), dtype=np.float32)
    
    for c in range(3):
        out_rgb[:, :, c] = bg_frame[:, :, c] * (1.0 - norm_alpha_p) + particle_canvas[:, :, c] * norm_alpha_p
        
    return out_rgb

if __name__ == "__main__":
    main()