from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math


model = MLPClassifier(hidden_layer_sizes=(32, 16), activation='relu', solver='adam', learning_rate_init=0.00001, max_iter=2000, batch_size=256, random_state=42)

input_rows = []
data = pd.read_csv("/Users/madelinesteiner/Downloads/ChampSim/L1D_access_rev17.csv") 

x = data[["PC", "Address"]]
y = data["L1D Miss"]

pc_stride = data["PC"].diff()
adr_stride = data["Address"].diff()

input_data_norm = zip(data["PC"], data["Address"], pc_stride, adr_stride)#remove any extra data in a column to make all columns the same length

for pc_adr, adr_adr, stridepc, strideadr in input_data_norm: 
    pc = format(pc_adr, "b").zfill(64) #take PC columns and convert entries to 64bit binary number
    encoded_pc = []
    for bit in pc:
        x = int(bit) #convert each entry in pc to actual interger representation(1 or 0)
        encoded_pc.append(x) #append each x into an array 

    adr = format(adr_adr, "b").zfill(64)#take adr columns and convert entries to 64bit binary number
    encoded_adr = []
    for bit in adr:
        x = int(bit) #convert each entry in adr to actual interger representation(1 or 0)
        encoded_adr.append(x) #append each x into an array 

    pc_calc_stride = np.binary_repr(np.float64(stridepc).view(np.int64), width=64)
    encoded_pc_calc_stride = []
    for bit in adr:
        x = int(bit)
        encoded_pc_calc_stride.append(x) #append each x into an array 
    
    adr_calc_stride = np.binary_repr(np.float64(strideadr).view(np.int64), width=64)#take adr columns and convert entries to 64bit binary number
    encoded_adr_calc_stride = []
    for bit in adr:
        x = int(bit)
        encoded_adr_calc_stride.append(x)#append each x into an array 
    
    result = encoded_pc + encoded_adr + encoded_pc_calc_stride + encoded_adr_calc_stride #combine the two to create a 64*4bit representation
    input_rows.append(result) #append the result into an array

x_encoded = np.array(input_rows)

# 20% testing and 80%training
x_train, x_test, y_train, y_test = train_test_split(x_encoded, y, test_size=0.2, random_state=42)

model.fit(x_train, y_train)
predictions = model.predict(x_test)

plt.figure(figsize=(10,4))
plt.subplot(1, 2, 1)
plt.plot(model.loss_curve_, color='blue', linewidth=2)
plt.title('Training Loss Curve')
plt.xlabel('Iterations (Epochs)')
plt.ylabel('Loss Value')
plt.grid(True)

confusion_mat = confusion_matrix(y_test, predictions)

plt.subplot(1, 2, 2)
confusion_mat_display = ConfusionMatrixDisplay(confusion_matrix=confusion_mat)
confusion_mat_display.plot(ax=plt.gca(), cmap='Blues', colorbar=False)
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

f1score = f1_score(y_test, predictions)
accuracy = accuracy_score(y_test, predictions)
recall = recall_score(y_test, predictions)
precision = precision_score(y_test, predictions)

print("Test Accuracy:", accuracy)
print("F1 Score:", f1score)
print("Recall:", recall)
print("Precision:", precision)

# This section is for future implementation to use the weights and biases in a CPU simulator
#print(model.coefs_[0].dtype)
#print(model.intercepts_[0].dtype)

#weights = model.coefs_
#bias = model.intercepts_

#verify predict_proba is outputting the expected probabilities for each weight and bias. This calculation would be used in a CPU simulator
#y1 = (X_test[0]@weights[0]) + bias[0]
#print(y1)
#y1 = np.maximum(0, y1)

#x1 = (y1@weights[1]) + bias[1]
#x1 = np.maximum(0, x1)

#z1 = (x1@weights[2]) + bias[2]
#z1 = 1/(1+ math.exp(-z1))
#print(z1)

#np.savetxt('weights1.csv', weights[0], delimiter=',')
#np.savetxt('weights2.csv', weights[1], delimiter=',')
#np.savetxt('weights3.csv', weights[2], delimiter=',')
#np.savetxt('bias1.csv', bias[0], delimiter=',')
#np.savetxt('bias2.csv', bias[1], delimiter=',')
#np.savetxt('bias3.csv', bias[2], delimiter=',')
#print(model.out_activation_)
#probabilities = model.predict_proba(X_test)
#print(probabilities)
