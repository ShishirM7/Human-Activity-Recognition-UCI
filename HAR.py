# %%
import numpy as np
import pandas as pd

path_x_train = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/train/X_train.txt"
path_y_train = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/train/y_train.txt"

# %%
# x_train = np.loadtxt(path_x_train)  # better array features in pandas
# y_train = np.loadtxt(path_y_train)

x_train = pd.read_csv(path_x_train, sep='\s+', header=None)
y_train = pd.read_csv(path_y_train, sep='\s+', header=None)
print(x_train.shape)
print(y_train.shape)


x_train.head(5)
# y_train.head(5)
# %%
