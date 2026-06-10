# Tiger-Species-Classification-Using-Deep-Learning
📌 Overview

This project is a deep learning-based web application that classifies tiger species from images. It identifies whether the uploaded image belongs to an Amur Tiger or a Bengal Tiger using a trained CNN/EfficientNet model. The system is deployed using a Flask web application for real-time predictions.

🎯 Objective

To build an AI-powered image classification system that can accurately identify tiger species and demonstrate practical applications of deep learning in wildlife conservation.

🧠 Model Details
Deep Learning Model: CNN / EfficientNet (Transfer Learning)
Input: Tiger image
Output: Predicted species (Amur / Bengal)
Trained model saved as: model.h5
Training script: train_model.py

🛠️ Tech Stack
Python
Flask
TensorFlow / Keras
OpenCV
NumPy
HTML, CSS, JavaScript

📁 Project Structure
app.py                - Flask application (main backend)
train_model.py       - Model training script
model.h5             - Trained model file
requirements.txt     - Dependencies
templates/           - HTML pages
static/              - CSS, JS, images, uploads
dataset_sample/      - Sample dataset (if included)
screenshots/         - Output images

🚀 How to Run the Project
1. Clone repository
git clone https://github.com/GeethanjaliMC011/Tiger-Species-Classification-Using-Deep-Learning.git
cd Tiger-Species-Classification-Using-Deep-Learning
2. Install dependencies
pip install -r requirements.txt
3. Run application
python app.py
4. Open in browser
http://127.0.0.1:5000/

🧪 Model Training (Optional)

To retrain the model:

python train_model.py

This will regenerate model.h5.

📸 Results
Upload tiger image
Model predicts species
Displayed on web interface

(Add screenshots in /screenshots folder)

📌 Key Features
Image upload-based prediction
Real-time classification
Deep learning model integration
Simple and responsive UI

🔮 Future Improvements
Add more tiger species classification
Improve accuracy with larger dataset
Deploy on cloud (Render / AWS / Heroku)
Add confidence score visualization

👩‍💻 Author
Geethanjali M
MCA Student | AI & Machine Learning Enthusiast

⭐ Note
This project is developed for academic and learning purposes to demonstrate deep learning-based image classification.
