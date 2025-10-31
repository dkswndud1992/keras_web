from flask import Flask, render_template, request, jsonify, send_file
import tensorflow as tf
import io
import os
from contextlib import redirect_stdout

app = Flask(__name__, template_folder='templates')

# Ensure a directory exists for temporary model files
if not os.path.exists('models'):
    os.makedirs('models')

def build_model_from_request(layers_data):
    model = tf.keras.Sequential()
    for i, layer_data in enumerate(layers_data):
        layer_type = layer_data['type']
        params = layer_data['params']
        
        input_shape = None
        if i == 0:
            if layer_type == 'Dense':
                input_shape = (784,) 
            elif layer_type in ['Conv2D', 'MaxPooling2D']:
                input_shape = (28, 28, 1)

        if layer_type == 'Dense':
            layer = tf.keras.layers.Dense(units=int(params.get('units', 128)), input_shape=input_shape)
        elif layer_type == 'Conv2D':
            kernel_size = eval(params.get('kernel_size', '(3, 3)'))
            layer = tf.keras.layers.Conv2D(filters=int(params.get('filters', 32)), kernel_size=kernel_size, input_shape=input_shape)
        elif layer_type == 'MaxPooling2D':
            pool_size = eval(params.get('pool_size', '(2, 2)'))
            layer = tf.keras.layers.MaxPooling2D(pool_size=pool_size, input_shape=input_shape)
        elif layer_type == 'Flatten':
            layer = tf.keras.layers.Flatten(input_shape=input_shape)
        elif layer_type == 'Dropout':
            layer = tf.keras.layers.Dropout(rate=float(params.get('rate', 0.5)))
        else:
            continue
            
        model.add(layer)
    return model

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate_model', methods=['POST'])
def generate_model():
    layers_data = request.json['layers']
    model = build_model_from_request(layers_data)

    stream = io.StringIO()
    with redirect_stdout(stream):
        model.summary()
    summary = stream.getvalue()
    
    return jsonify({'summary': summary})

@app.route('/download_model', methods=['POST'])
def download_model():
    layers_data = request.json['layers']
    model = build_model_from_request(layers_data)
    
    model_path = os.path.join('models', 'model.h5')
    model.save(model_path)
    
    return send_file(model_path, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)