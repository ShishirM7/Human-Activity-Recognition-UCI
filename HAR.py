#%%
import numpy as np
import pandas as pd
# import seaborn as sns
import matplotlib.pyplot as plt

path_x_train = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/train/X_train.txt"
path_y_train = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/train/y_train.txt"
path_x_test = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/test/X_test.txt"
path_y_test = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/test/y_test.txt"

path_subject_train = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/train/subject_train.txt"
path_subject_test  = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/test/subject_test.txt"

#%%
features = list()
with open('C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/features.txt') as f:
    features = [line.split()[1] for line in f.readlines()]

print('No of Features: {}'.format(len(features)))

seen = {}
uniq_features = []

for x in features:
    if x not in seen:
        uniq_features.append(x)
        seen[x] = 1
    else:
        new_name = f"{x}_{seen[x]}"
        uniq_features.append(new_name)
        seen[x] += 1
        
len(uniq_features)

#%%
# x_train = np.loadtxt(path_x_train)  # better array features in pandas
# y_train = np.loadtxt(path_y_train)

x_train = pd.read_csv(path_x_train, sep='\s+', header=None, names=uniq_features)
x_train['subject'] = pd.read_csv(path_subject_train, header=None)

y_train = pd.read_csv(path_y_train, sep='\s+', header=None, names=['Activity'])
y_train_labels = y_train['Activity'].map({1: 'WALKING', 2:'WALKING_UPSTAIRS',3:'WALKING_DOWNSTAIRS', 4:'SITTING', 5:'STANDING',6:'LAYING'})

train = x_train
train['Activity'] = y_train
train['ActivityName'] = y_train_labels
train.sample()

train.shape

#%%
x_test = pd.read_csv(path_x_test, sep='\s+', header=None, names=uniq_features)
x_test['subject'] = pd.read_csv(path_subject_test, header=None)

y_test = pd.read_csv(path_y_test, sep='\s+', header=None, names=['Activity'])
y_test_labels = y_test['Activity'].map({1: 'WALKING', 2:'WALKING_UPSTAIRS',3:'WALKING_DOWNSTAIRS', 4:'SITTING', 5:'STANDING',6:'LAYING'})

test = x_test
test['Activity'] = y_test
test['ActivityName'] = y_test_labels
test.sample()

test.shape

print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)


x_train.head(5)
#y_train.head(5)

# %%
print(train['subject'].nunique())       
print(train['ActivityName'].nunique())   


#%%
plt.title('No of Datapoints per Activity', fontsize=15)
counts = train["ActivityName"].value_counts().sort_index()
plt.bar(counts.index, counts.values)
plt.xticks(rotation=90)
plt.show()

# %%

train[['subject', 'ActivityName']] = train[['subject', 'ActivityName']].astype('category')

counts = pd.crosstab(train['subject'], train['ActivityName'])

counts.plot(kind='bar',figsize=(12, 6))

plt.xlabel("Subject")
plt.ylabel("Count")
plt.title("Activity count per subject")
#plt.xticks(x + width * (len(activities) - 1) / 2, subjects)
plt.legend(title="ActivityName")

plt.tight_layout()
plt.show()



# %%
columns = train.columns

# Removing '()' from column names
columns = columns.str.replace('[()]','')
columns = columns.str.replace('[-]', '')
columns = columns.str.replace('[,]','')

train.columns = columns
test.columns = columns

test.columns

# %%
train.to_csv('C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/csv_files/train.csv', index=False)
test.to_csv('C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/csv_files/test.csv', index=False)
# %%
