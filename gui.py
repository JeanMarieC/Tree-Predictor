import customtkinter as ctk
import numpy as np
import tensorflow as tf
import joblib
from tkinter import messagebox
import os
from tkinter import Canvas

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

class TreePredictionApp:
    def __init__(self):
        
        self.root = ctk.CTk()
        self.root.title("🌲 Tree Species Prediction - Forest Edition 🌲")
        self.root.geometry("600x500")
        self.create_forest_background()
        self.load_model_and_encoders()
        self.create_widgets()
        
    def load_model_and_encoders(self):
        try:
            self.model = tf.keras.models.load_model('tree_prediction_model.h5')
            self.scaler = joblib.load('scaler.pkl')
            self.soil_encoder = joblib.load('soil_encoder.pkl')
            self.label_encoder = joblib.load('label_encoder.pkl')
            print("Model and encoders loaded successfully!")
        except FileNotFoundError as e:
            messagebox.showerror("Error", f"Model files not found. Please run train_model.py first.\nError: {e}")
            self.root.destroy()

    def create_forest_background(self):
        self.bg_canvas = Canvas(self.root, width=600, height=500, highlightthickness=0)
        self.bg_canvas.place(x=0, y=0)
        for i in range(500):
            if i < 200:
                blue_intensity = int(135 + (i * 0.3))
                color = f"#{hex(min(blue_intensity, 255))[2:].zfill(2)}{hex(min(blue_intensity + 20, 255))[2:].zfill(2)}{hex(min(blue_intensity + 40, 255))[2:].zfill(2)}"
            
            else:
                green_intensity = int(40 + ((i - 200) * 0.1))
                color = f"#{hex(min(20, 255))[2:].zfill(2)}{hex(min(green_intensity, 100))[2:].zfill(2)}{hex(min(20, 255))[2:].zfill(2)}"

            self.bg_canvas.create_line(0, i, 600, i, fill=color, width=1)

        self.draw_forest_silhouettes()

    def draw_forest_silhouettes(self):
        tree_positions = [50, 120, 180, 420, 480, 550]
        for x in tree_positions:
            self.bg_canvas.create_rectangle(x-8, 350, x+8, 450, fill="#1a4a1a", outline="")
            if x % 3 == 0:
                
                self.bg_canvas.create_polygon(x, 250, x-40, 350, x+40, 350, fill="#0d2818", outline="")
                self.bg_canvas.create_polygon(x, 280, x-30, 350, x+30, 350, fill="#1a4a1a", outline="")
            else:
                
                self.bg_canvas.create_oval(x-35, 280, x+35, 350, fill="#0d2818", outline="")
                self.bg_canvas.create_oval(x-25, 290, x+25, 340, fill="#1a4a1a", outline="")

        self.bg_canvas.create_polygon(0, 200, 150, 120, 300, 180, 450, 100, 600, 160, 600, 200, 0, 200,
                                    fill="#2c5530", outline="")

    def create_widgets(self):
        title_label = ctk.CTkLabel(
            self.root,
            text="🌲 Tree Species Prediction 🌲",
            font=ctk.CTkFont(size=24, weight="bold"),
            text_color="#90EE90"  
        )
        title_label.pack(pady=20)
        main_frame = ctk.CTkFrame(self.root, fg_color=("#2b2b2b", "#1a1a1a"))
        main_frame.pack(pady=20, padx=40, fill="both", expand=True)
        self.create_input_fields(main_frame)
        predict_btn = ctk.CTkButton(
            main_frame,
            text="Predict Tree Species",
            command=self.predict_tree,
            font=ctk.CTkFont(size=16, weight="bold"),
            height=40
        )
        predict_btn.pack(pady=20)
        self.result_frame = ctk.CTkFrame(main_frame)
        self.result_frame.pack(pady=10, padx=20, fill="x")
        self.result_label = ctk.CTkLabel(
            self.result_frame,
            text="Enter values and click predict to see recommended tree species",
            font=ctk.CTkFont(size=14)
        )
        self.result_label.pack(pady=20)
        
    def create_input_fields(self, parent):
        
        sunlight_frame = ctk.CTkFrame(parent)
        sunlight_frame.pack(pady=10, padx=20, fill="x")
        
        ctk.CTkLabel(sunlight_frame, text="Sunlight Hours (per day):", font=ctk.CTkFont(size=14)).pack(side="left", padx=10)
        self.sunlight_entry = ctk.CTkEntry(sunlight_frame, placeholder_text="e.g., 8")
        self.sunlight_entry.pack(side="right", padx=10)
        
        
        rainfall_frame = ctk.CTkFrame(parent)
        rainfall_frame.pack(pady=10, padx=20, fill="x")
        
        ctk.CTkLabel(rainfall_frame, text="Rainfall (mm per year):", font=ctk.CTkFont(size=14)).pack(side="left", padx=10)
        self.rainfall_entry = ctk.CTkEntry(rainfall_frame, placeholder_text="e.g., 1200")
        self.rainfall_entry.pack(side="right", padx=10)
        
        
        altitude_frame = ctk.CTkFrame(parent)
        altitude_frame.pack(pady=10, padx=20, fill="x")
        
        ctk.CTkLabel(altitude_frame, text="Elevation (meters):", font=ctk.CTkFont(size=14)).pack(side="left", padx=10)
        self.altitude_entry = ctk.CTkEntry(altitude_frame, placeholder_text="e.g., 1300")
        self.altitude_entry.pack(side="right", padx=10)
        
       
        soil_frame = ctk.CTkFrame(parent)
        soil_frame.pack(pady=10, padx=20, fill="x")
        
        ctk.CTkLabel(soil_frame, text="Soil Type:", font=ctk.CTkFont(size=14)).pack(side="left", padx=10)
        self.soil_dropdown = ctk.CTkComboBox(
            soil_frame, 
            values=["loam", "clay", "sandy"],
            state="readonly"
        )
        self.soil_dropdown.pack(side="right", padx=10)
        self.soil_dropdown.set("loam")  # Default value
        
    def predict_tree(self):
        try:
            
            sunlight = float(self.sunlight_entry.get())
            rainfall = float(self.rainfall_entry.get())
            altitude = float(self.altitude_entry.get())
            soil_type = self.soil_dropdown.get()
            
            
            if sunlight <= 0 or rainfall <= 0 or altitude < 0:
                messagebox.showerror("Error", "Please enter valid positive values")
                return
            numeric_features = np.array([[sunlight, rainfall, altitude]])
            numeric_scaled = self.scaler.transform(numeric_features)
            soil_encoded = self.soil_encoder.transform([[soil_type]])
            input_features = np.hstack([numeric_scaled, soil_encoded])
            prediction_probs = self.model.predict(input_features, verbose=0)
            predicted_class = np.argmax(prediction_probs[0])
            confidence = np.max(prediction_probs[0])
            predicted_species = self.label_encoder.inverse_transform([predicted_class])[0]
            species_display = predicted_species.replace('_', ' ').title()
            result_text = f"Recommended Tree Species:\n\n{species_display}\n\nConfidence: {confidence:.2%}"
            self.result_label.configure(text=result_text, font=ctk.CTkFont(size=16, weight="bold"))
            
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numeric values for sunlight, rainfall, and altitude")
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred during prediction: {str(e)}")
    
    def run(self):
        """Start the GUI application"""
        self.root.mainloop()

if __name__ == "__main__":
    app = TreePredictionApp()
    app.run()
