from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# Set the template folder
template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'templates'))
app.template_folder = template_dir

# Load model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    # Get form values
    int_features = [int(x) for x in request.form.values()]
    final = [np.array(int_features)]

    # Debug print
    print(f'Input Features: {int_features}')

    # Make prediction
    prediction = model.predict_proba(final)
    output = '{0:.{1}f}'.format(prediction[0][1], 2)

    # Determine message
    if float(output) > 0.5:
        result_text = f'You need a treatment. Probability of mental illness is {output}'
    else:
        result_text = f'You do not need treatment. Probability of mental illness is {output}'

    # Return result on home page
    return render_template('index.html', pred=result_text)

if __name__ == '__main__':
    app.run(debug=True)
