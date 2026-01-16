""" For full transparency: this model is mostly AI generated. The prompt was based on the model description in Ghoddossian et al. (2019) "A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection" (page 5 "Feature Transformation Layer..." to equation 11) """

import tensorflow as tf
from tensorflow.keras import layers, models, activations, optimizers

class GhoddoosianModel(tf.keras.Model):
    def __init__(self, L, H, L1, L4, delta=1.253):
        super(GhoddoosianModel, self).__init__()
        
        # Feature Transformation Layer
        self.feature_transform = layers.Dense(units=L, activation='relu')
        
        # HM-LSTM Layer
        self.hm_lstms = [
            layers.LSTM(H, return_sequences=True) for _ in range(3) # Return sequences
            # also 4 LSTM layers (HM-LSTM)
        ]
        # Fully Connected Layers
        self.fc_layers = [
            layers.Dense(units=L1, activation='relu') for _ in range(3)
        ]
        self.fc_layers.append(layers.Dense(units=L4, activation='relu'))  # Last layer
        
        # Regression Layer
        self.regression_layer = layers.Dense(units=1)
        
        # Class thresholds
        self.class_thresholds = [0.0, 3.3, 6.6, 10.0]
        
        self.delta = delta

        # does this work in here?
        self.compile(
            optimizer=optimizers.Adam(),
            loss=self.compute_loss
        )
        
    def call(self, blink_vectors):
        # Reshape the input to be (batch_size, time_steps, features)
        #T = tf.shape(blink_vectors)[0]  # Number of time steps
        #blink_vectors = tf.expand_dims(blink_vectors, axis=0)  # Add batch dimension

        # Transform the blink vectors from 4D to L-dimensional space
        F = self.feature_transform(blink_vectors)
        
        # Pass through the HM-LSTM
        for lstm in self.hm_lstms:
            F = lstm(F)
        lstm_output = F
        #lstm_output = self.hm_lstm(F)  # Output shape: (1, T, H)

        # Take the last output of the LSTM for fully connected layers
        lstm_output = lstm_output[:, -1, :]  # Shape (1, H)

        # Fully connected layers
        e1 = []
        for fc in self.fc_layers:
            lstm_output = fc(lstm_output)
            e1.append(lstm_output)
        
        # Concatenate outputs
        e1_concat = tf.concat(e1, axis=1)  # Shape should now be (1, L*number_of_layers)
        
        # Final regression output
        out = 10 * activations.sigmoid(self.regression_layer(e1_concat))
        
        return out

    def classify_output(self, out):
        """ Discretizes the output into classes """
        out_class = tf.where((out >= self.class_thresholds[0]) & (out < self.class_thresholds[1]), 0,
                    tf.where((out >= self.class_thresholds[1]) & (out <= self.class_thresholds[2]), 1,
                    tf.where((out > self.class_thresholds[2]) & (out <= self.class_thresholds[3]), 2, 3)))
        return out_class

    def compute_loss(self, x, predictions, targets, w):
        """ Computes the loss that penalizes predictions based on the distance to true labels 
        x and w are dummy inputs, needed by keras.
        """
        loss = tf.reduce_mean(tf.maximum(0.0, tf.square( tf.norm(predictions - targets) ) - self.delta))
        return loss
"""
# Instantiate the model
L = 10  # Example dimensionality
H = 64  # Hidden size for LSTM
L1 = 32  # Number of units in fully connected layers
L4 = 16  # Number of units in the last fully connected layer
delta = 1.253  # Margin for loss function

model = BlinkDrowsinessModel(L, H, L1, L4, delta)

# Compile the model with an optimizer
model.compile(optimizer=optimizers.Adam(),
              loss=model.compute_loss)

# Example input shape
# Dummy data shaped (T, 4) where T is the number of time steps
dummy_blink_vectors = tf.random.normal((100, 4))  # 5 time steps

# Run the model with the dummy data
predictions = model(dummy_blink_vectors)

# Get predicted classes
predicted_classes = model.classify_output(predictions)
print(f"Predicted Drowsiness Level: {predicted_classes.numpy()}")
"""