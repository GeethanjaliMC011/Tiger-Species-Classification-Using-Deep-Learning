# 🐯 Tiger Species Classification Web App

This project is an intelligent image classification system that can identify whether a given image of a tiger belongs to the **Bengal Tiger** or the **Amur Tiger** species.  
It uses a **deep learning model (EfficientNetB0)** combined with a **Flask web application** to provide a smooth, user-friendly interface where you can upload tiger images and get instant predictions.

---

## 📌 Project Overview

- **Model**: Built with EfficientNetB0 using transfer learning for high accuracy.  
- **Web App**: Flask-based application with a responsive design for easy interaction.  
- **Prediction Features**: Upload tiger images, get predictions, see confidence levels, and view prediction history.  
- **Storage**: Saves every prediction in a history log (`prediction_history.csv`).  
- **Use Case**: Helpful in wildlife research, education, and demonstrating AI in real-world applications.

---

## 🔄 Workflow of the Project

1. **Image Upload**: User uploads a tiger image through the web interface.  
2. **Preprocessing**: The uploaded image is processed into the format required by the model.  
3. **Prediction**: The trained EfficientNetB0 model classifies the image as either Bengal Tiger or Amur Tiger.  
4. **Results Display**: The species name and confidence score are shown with the image.  
5. **History Log**: Predictions are saved for later review and displayed in the History page.  

---

## 🛠️ Requirements

Make sure you have **Python 3.8+** installed.  
The required libraries are listed in **requirements.txt**:

- Flask  
- Werkzeug  
- TensorFlow  
- Keras  
- NumPy  
- Pillow  
- Matplotlib  
- Pandas  
- Scikit-learn  
- Gunicorn  

To install all at once:

```bash
pip install -r requirements.txt


🚀 How to Run the Project
Follow these steps after unzipping the project folder:

Unzip the Project Folder
    Extract the files into your desired location.
    Navigate to the Project Directory [Tiger_Species_Classification]
        cd Tiger_Species_Classification

Create and Activate Virtual Environment
    python -m venv venv
        venv\Scripts\activate   

Install Required Packages
    pip install -r requirements.txt

Start the Application
    python app.py

Open the App in Browser
    Visit 👉 http://127.0.0.1:5000

Using run.bat (Easy Start on Windows)
    Double-click run.bat to start the app and open the browser automatically.

📂 Project Structure
project_folder/
│
├── dataset/                # Training, validation, and test images
├── model/                  # Trained model files
│   └── tiger_classifier_model.h5
├── static/                 # CSS, uploaded files, and images
├── templates/              # HTML templates (index, result, history)
├── app.py                  # Flask application
├── utils/                  # Helper functions (utils.py)
├── precheck.py             # Runs environment & file checks
├── requirements.txt        # Project dependencies
├── run.bat                 # Easy launcher script (Windows)
└── prediction_history.csv  # Stores previous predictions

Conclusion
This project shows how deep learning and web technology can work together to solve a real-world wildlife problem.
It not only performs accurate tiger species classification but also offers a user-friendly, interactive platform that makes AI accessible to everyone.