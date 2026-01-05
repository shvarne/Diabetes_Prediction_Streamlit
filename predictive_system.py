# predictive_system.py
# -*- coding: utf-8 -*-

import numpy as np
import pickle

# Load trained model
loaded_model = pickle.load(open(
    'D:/Generative AI (Ml, Dl, etc)/Machine Learning Algos and Practice/Diabetes prediction Project/trained_model.sav','rb'))

# OPTIONAL: load scaler if used during training
scaler = pickle.load(open('D:/Generative AI (Ml, Dl, etc)/Machine Learning Algos and Practice/Diabetes prediction Project/scaler.sav','rb'))

# Test input data (can replace with any values)
input_data = (4, 110, 92, 0, 0, 37.6, 0.191, 30)

# Convert to NumPy array and reshape
input_data = np.asarray(input_data).reshape(1, -1)

# OPTIONAL: apply scaler if used
input_data = scaler.transform(input_data)

# Make prediction
prediction = loaded_model.predict(input_data)

# Display result
if prediction[0] == 0:
    print('The person is Non-Diabetic')
else:
    print('The person is Diabetic')
