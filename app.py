import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import pandas as pd

# ------------------------------
# 1. Load the CSV with Disease Data
# ------------------------------
CSV_FILE = "crop_data.csv"  # Ensure this file is in the same directory
try:
    disease_df = pd.read_csv(CSV_FILE)
    # Remove extra spaces from column names if any
    disease_df.columns = disease_df.columns.str.strip()
    print("Loaded CSV columns:", disease_df.columns.tolist())
except Exception as e:
    messagebox.showerror("Error", f"Failed to load CSV: {e}")
    disease_df = pd.DataFrame()  # Fallback to an empty DataFrame if loading fails

# ------------------------------
# 2. Hill-Climbing Threshold Functions
# ------------------------------
def evaluate_threshold(threshold, gray_image):
    """
    Computes fitness by calculating the absolute difference between the mean pixel values
    of the two regions (pixels above and below the threshold).
    """
    _, binary = cv2.threshold(gray_image, threshold, 255, cv2.THRESH_BINARY)
    region_white = gray_image[binary == 255]
    region_black = gray_image[binary == 0]

    # Return 0 if one region is empty
    if region_white.size == 0 or region_black.size == 0:
        return 0

    fitness = abs(np.mean(region_white) - np.mean(region_black))
    return fitness

def hill_climb_threshold(gray_image, initial_threshold=127, step=1, max_iterations=100):
    """
    Uses hill-climbing to find the threshold that maximizes the fitness.
    """
    current_threshold = initial_threshold
    current_fitness = evaluate_threshold(current_threshold, gray_image)

    for _ in range(max_iterations):
        neighbors = []
        if current_threshold - step >= 0:
            neighbors.append(current_threshold - step)
        if current_threshold + step <= 255:
            neighbors.append(current_threshold + step)

        best_neighbor = current_threshold
        best_fitness = current_fitness

        for t in neighbors:
            fitness = evaluate_threshold(t, gray_image)
            if fitness > best_fitness:
                best_fitness = fitness
                best_neighbor = t

        if best_neighbor == current_threshold:
            break

        current_threshold = best_neighbor
        current_fitness = best_fitness

    return current_threshold, current_fitness

# ------------------------------
# 3. Disease Analysis Functions
# ------------------------------
def analyze_disease(binary_image, gray_image):
    """
    Calculates the diseased area (assumed to be the dark region where pixel value = 0)
    and matches the average intensity of that region against the CSV to identify a disease.
    """
    total_pixels = binary_image.size
    diseased_pixels = np.count_nonzero(binary_image == 0)
    diseased_ratio = (diseased_pixels / total_pixels) * 100

    diseased_region = gray_image[binary_image == 0]
    if diseased_region.size > 0:
        avg_intensity = np.mean(diseased_region)
    else:
        avg_intensity = 0

    # Classify severity based on arbitrary thresholds (for display purposes)
    if diseased_ratio < 10:
        severity = "Mild"
    elif diseased_ratio < 30:
        severity = "Moderate"
    else:
        severity = "Severe"

    # Lookup the disease in the CSV using the average intensity
    if not disease_df.empty:
        try:
            matched = disease_df[
                (disease_df["MinIntensity"] <= avg_intensity) &
                (disease_df["MaxIntensity"] >= avg_intensity)
            ]
        except KeyError:
            messagebox.showerror("Error", "CSV file does not contain the expected columns.")
            return diseased_ratio, severity, avg_intensity, "Unknown", "CSV error.", "N/A"

        if not matched.empty:
            row = matched.iloc[0]
            disease_name = row["DiseaseName"]
            description = row["Description"]
            remedy = row["Remedy"]
        else:
            disease_name = "Unknown"
            description = "No matching disease found in CSV."
            remedy = "Consult an expert."
    else:
        disease_name = "Unknown"
        description = "CSV data not loaded."
        remedy = "N/A"

    return diseased_ratio, severity, avg_intensity, disease_name, description, remedy

# ------------------------------
# 4. Tkinter GUI and Main Logic
# ------------------------------
def upload_and_analyze():
    """
    Opens a file dialog to upload a leaf image, processes the image, applies the
    hill-climbing threshold segmentation, analyzes the diseased region, and then
    displays both the images and the disease information from the CSV.
    """
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")])
    if not file_path:
        return

    image_cv = cv2.imread(file_path)
    if image_cv is None:
        messagebox.showerror("Error", "Could not open image.")
        return

    # Convert image to grayscale for thresholding
    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

    # Determine optimal threshold using hill climbing
    optimal_threshold, fitness = hill_climb_threshold(gray)
    _, binary = cv2.threshold(gray, optimal_threshold, 255, cv2.THRESH_BINARY)

    # Analyze the binary image to estimate diseased area and match disease details from CSV
    diseased_ratio, severity, avg_intensity, disease_name, desc, remedy = analyze_disease(binary, gray)

    # Convert images to a format suitable for Tkinter display
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    original_pil = Image.fromarray(image_rgb)
    binary_pil = Image.fromarray(binary)

    # Resize images for display
    original_pil.thumbnail((300, 300))
    binary_pil.thumbnail((300, 300))

    original_tk = ImageTk.PhotoImage(original_pil)
    binary_tk = ImageTk.PhotoImage(binary_pil)

    original_label.config(image=original_tk)
    original_label.image = original_tk
    binary_label.config(image=binary_tk)
    binary_label.image = binary_tk

    # Build result string to display
    results = (
        f"Optimal Threshold: {optimal_threshold}\n"
        f"Fitness: {fitness:.2f}\n\n"
        f"Diseased Area: {diseased_ratio:.2f}% ({severity})\n"
        f"Avg Diseased Intensity: {avg_intensity:.2f}\n\n"
        f"Disease Detected: {disease_name}\n"
        f"Description: {desc}\n"
        f"Remedy: {remedy}"
    )
    result_label.config(text=results)

# ------------------------------
# 5. Tkinter GUI Setup
# ------------------------------
root = tk.Tk()
root.title("Crop Disease Detection")
root.geometry("750x650")

upload_btn = tk.Button(root, text="Upload Leaf Image", command=upload_and_analyze,
                       bg="green", fg="white", font=("Arial", 12))
upload_btn.pack(pady=10)

result_label = tk.Label(root, text="Results will be displayed here.", font=("Arial", 12), justify="left")
result_label.pack(pady=10)

# Frame to hold image displays
image_frame = tk.Frame(root)
image_frame.pack(pady=10)

original_label = tk.Label(image_frame)
original_label.pack(side="left", padx=10)

binary_label = tk.Label(image_frame)
binary_label.pack(side="right", padx=10)

root.mainloop()


