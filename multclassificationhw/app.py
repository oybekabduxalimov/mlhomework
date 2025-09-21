import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import pickle

class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Recognizer")
        self.canvas_width = 280
        self.canvas_height = 280

        # Load trained model and scaler
        try:
            with open('mnist_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            with open('mnist_scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
        except FileNotFoundError:
            print("Error: Model or scaler not found. Please run your training script first.")
            self.root.quit()

        # Drawing canvas
        self.canvas = tk.Canvas(self.root, width=self.canvas_width, height=self.canvas_height, bg='white')
        self.canvas.pack(pady=10)

        # Create a blank PIL image to draw on
        self.image = Image.new('L', (self.canvas_width, self.canvas_height), 255)  # white background
        self.draw = ImageDraw.Draw(self.image)

        # Mouse bindings
        self.canvas.bind("<B1-Motion>", self.draw_line)
        self.canvas.bind("<Button-1>", self.start_draw)

        # Buttons
        self.clear_button = tk.Button(self.root, text="Clear", command=self.clear_canvas, bg="blue", fg="white")
        self.clear_button.pack(side=tk.LEFT, padx=5)

        self.recognize_button = tk.Button(self.root, text="Recognize", command=self.recognize_digit, bg="green", fg="white")
        self.recognize_button.pack(side=tk.LEFT, padx=5)

        # Result display
        self.result_label = tk.Label(self.root, text="Draw a digit and click Recognize", font=("Arial", 14))
        self.result_label.pack(pady=10)

        # Drawing state
        self.last_x = None
        self.last_y = None

    def start_draw(self, event):
        self.last_x, self.last_y = event.x, event.y

    def draw_line(self, event):
        if self.last_x is not None:
            self.canvas.create_line(
                (self.last_x, self.last_y, event.x, event.y),
                width=14, fill='black', capstyle=tk.ROUND, smooth=True
            )
            self.draw.line(
                [self.last_x, self.last_y, event.x, event.y], fill=0, width=14
            )
        self.last_x, self.last_y = event.x, event.y

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new('L', (self.canvas_width, self.canvas_height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="Draw a digit and click Recognize")
        self.last_x = None
        self.last_y = None

    def recognize_digit(self):
        try:
            # Step 1: Invert image (black background, white digit)
            inverted = ImageOps.invert(self.image)

            # Step 2: Resize to 28x28 (MNIST standard)
            resized = inverted.resize((28, 28), resample=Image.Resampling.LANCZOS)

            # Optional debug image
            resized.save("debug_resized_input.png")

            # Step 3: Convert to NumPy array
            img_array = np.array(resized).astype(np.float32) / 255.0  # Normalize to [0, 1]

            # Step 4: Flatten to 1D vector (784,)
            img_flat = img_array.flatten()

            # Step 5: Scale with the same scaler used in training
            img_scaled = self.scaler.transform([img_flat])

            # Step 6: Predict
            prediction = self.model.predict(img_scaled)[0]

            self.result_label.config(text=f"Predicted digit: {prediction} 🎉")

        except Exception as e:
            self.result_label.config(text=f"Error: {e}")

# Run the app
if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()
