from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os



# create app
app = Flask(__name__)

# load the trained model
model = load_model('models/model.h5')

# class labels
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# define the upload folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# helper or predicted function
def predict_tumor(image_path, model):
    img = load_img(image_path, target_size=(128,128))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # prediction
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions)[0]
    confidence_score = np.max(predictions, axis=1)[0]

    # determine the class
    if class_labels[predicted_class_index] == 'notumor':
      return 'No Tumor Detected', confidence_score
    else:
      result = f'Tumor: {class_labels[predicted_class_index]}'


# Routes
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method=='POST':
        # handle file upload
        file = request.files['file']

        if file:
            # save the file
            file_location = os.path.join(app.config('UPLOAD_FOLDER'), file.filename)
            file.save(file_location)

            # predict results
            result, confidence = predict_tumor(file_location)

            # return results along with image path for display
            return render_template('index.html', result=result, confidence=f'{confidence*100:.2f%}', file_path=f'/uploads/{file.filename}')
        
    return render_template('index.html', result=None)

# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
   return send_from_directory(app.config['UPLOAD_FOLDER'], filename)
# python main
if __name__ == '__main__':
   app.run(debug=True)