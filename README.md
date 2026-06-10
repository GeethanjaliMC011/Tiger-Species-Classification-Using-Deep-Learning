# Tiger-Species-Classification-Using-Deep-Learning
📌 Project Overview

This project focuses on classifying tiger species using deep learning techniques. The model is trained to identify and differentiate between Amur Tiger and Bengal Tiger from uploaded images. A web application is built using Flask to allow users to upload images and get real-time predictions.

🎯 Objective

To develop an AI-based image classification system that can accurately identify tiger species and demonstrate the use of deep learning in wildlife conservation applications.

🧠 Model Architecture
EfficientNet / CNN-based Deep Learning Model
Image preprocessing and augmentation applied
Trained on labeled dataset of tiger species images
Model saved as model.h5

🛠️ Technologies Used
Python
Flask (Web Framework)
TensorFlow / Keras
OpenCV
HTML, CSS, JavaScript
NumPy, Pandas

📁 Project Structure
app.py                - Flask application
train_model.py       - Model training script
model.h5             - Trained deep learning model
requirements.txt     - Required dependencies
templates/           - HTML pages
static/              - CSS, JS, images, uploads
dataset_sample/      - Sample dataset
screenshots/         - Project output images

🚀 How to Run the Project
1. Clone the repository
git clone <your-repo-link>
cd <repo-name>
2. Install dependencies
pip install -r requirements.txt
3. Run the application
python app.py
4. Open in browser
http://127.0.0.1:5000/

🧪 Model Training (Optional)

To retrain the model:

python train_model.py

This will generate or update model.h5.

📸 Output Screenshots

(Add screenshots of your web app here)

📊 Features
Upload tiger image for prediction
Real-time classification
Clean web interface
Deep learning-based accuracy
Simple and interactive UI

📌 Future Improvements
Add more tiger species
Improve accuracy with larger dataset
Deploy on cloud (AWS / Render / Heroku)
Add confidence score visualization

👩‍💻 Author
Geethanjali M
MCA Student | Machine Learning & Data Science Enthusiast

⭐ Note
This project is built for educational and academic purposes to demonstrate deep learning-based image classification.
