import pickle
import numpy as np

# Load the pickle file
with open('training_data.pkl', 'rb') as f:
    data = pickle.load(f)

# Create a new structured array with the missing field
dtype = np.dtype([('left_child', '<i8'), ('right_child', '<i8'), ('feature', '<i8'), ('threshold', '<f8'), ('impurity', '<f8'), ('n_node_samples', '<i8'), ('weighted_n_node_samples', '<f8'), ('missing_go_to_left', 'u1')])
new_data = np.empty(len(data), dtype=dtype)

# Copy the existing fields
new_data['left_child'] = data['left_child']
new_data['right_child'] = data['right_child']
new_data['feature'] = data['feature']
new_data['threshold'] = data['threshold']
new_data['impurity'] = data['impurity']
new_data['n_node_samples'] = data['n_node_samples']
new_data['weighted_n_node_samples'] = data['weighted_n_node_samples']

# Initialize the missing field with a default value (e.g., 0)
new_data['missing_go_to_left'] = 0

# Save the modified pickle file
with open('model_modified.pkl', 'wb') as f:
    pickle.dump(new_data, f)