#%%
import numpy as np
import pandas as pd
import seaborn as sns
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

# Removing '()', '-', and ',' from column names using explicit regex
columns = columns.str.replace('[()]', '', regex=True)
columns = columns.str.replace('[-]', '', regex=True)
columns = columns.str.replace('[,]', '', regex=True)

train.columns = columns
test.columns = columns

# %%
train.to_csv('C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/csv_files/train.csv', index=False)
test.to_csv('C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset/csv_files/test.csv', index=False)

# %%
sns.set_style('whitegrid')
plt.rcParams['font.family'] = 'Dejavu Sans'

plt.figure(figsize=(16,8))
plt.title('Data provided by each user', fontsize=20)
sns.countplot(x='subject',hue='ActivityName', data = train)
plt.show()

# %%
plt.title('No of Datapoints per Activity', fontsize=15)
sns.countplot(train.ActivityName)
plt.xticks(rotation=90)
plt.show()

# %%
sns.set_palette("Set1", desat=0.80)
facetgrid = sns.FacetGrid(train, hue='ActivityName', height=6, aspect=2)

# Use sns.kdeplot instead of the deprecated sns.distplot with hist=False
facetgrid.map(sns.kdeplot, 'tBodyAccMagmean').add_legend()

plt.annotate("Stationary Activities", xy=(-0.956,17), xytext=(-0.9, 23), size=20,\
            va='center', ha='left',\
            arrowprops=dict(arrowstyle="simple",connectionstyle="arc3,rad=0.1"))

plt.annotate("Moving Activities", xy=(0,3), xytext=(0.2, 9), size=20,\
            va='center', ha='left',\
            arrowprops=dict(arrowstyle="simple",connectionstyle="arc3,rad=0.1"))
plt.show()

#%%
# -------------------------------------------------------------------------
# Data Preparation for Modeling
# -------------------------------------------------------------------------
print("Preparing data for modeling...")

# Get X and y for training
X_train = train.drop(['subject', 'Activity', 'ActivityName'], axis=1)
y_train = train['ActivityName']

# Get X and y for testing
X_test = test.drop(['subject', 'Activity', 'ActivityName'], axis=1)
y_test = test['ActivityName']

print('X_train and y_train : ({},{})'.format(X_train.shape, y_train.shape))
print('X_test  and y_test  : ({},{})'.format(X_test.shape, y_test.shape))

#%%
# -------------------------------------------------------------------------
# Utility Functions for Model Evaluation
# -------------------------------------------------------------------------
import itertools
from datetime import datetime
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

# Labels for the confusion matrix
labels = sorted(train['ActivityName'].unique())

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

def perform_model(model, X_train, y_train, X_test, y_test, class_labels, cm_normalize=True, print_cm=True, cm_cmap=plt.cm.Greens):
    results = dict()
    
    # Train the model
    train_start_time = datetime.now()
    print('Training the model...')
    model.fit(X_train, y_train)
    print('Done \n')
    train_end_time = datetime.now()
    results['training_time'] =  train_end_time - train_start_time
    print('training_time (HH:MM:SS.ms) - {}\n'.format(results['training_time']))
    
    # Predict test data
    print('Predicting test data...')
    test_start_time = datetime.now()
    y_pred = model.predict(X_test)
    test_end_time = datetime.now()
    print('Done \n')
    results['testing_time'] = test_end_time - test_start_time
    print('testing time (HH:MM:SS:ms) - {}\n'.format(results['testing_time']))
    results['predicted'] = y_pred
   
    # Calculate overall accuracy
    accuracy = metrics.accuracy_score(y_true=y_test, y_pred=y_pred)
    results['accuracy'] = accuracy
    print('---------------------')
    print('|      Accuracy      |')
    print('---------------------')
    print('\n    {}\n\n'.format(accuracy))
    
    # Confusion matrix
    cm = metrics.confusion_matrix(y_test, y_pred)
    results['confusion_matrix'] = cm
    if print_cm: 
        print('--------------------')
        print('| Confusion Matrix |')
        print('--------------------')
        print('\n {}'.format(cm))
        
    # Plot confusion matrix
    plt.figure(figsize=(8,8))
    plt.grid(visible=False) # Updated from deprecated b=False
    plot_confusion_matrix(cm, classes=class_labels, normalize=True, title='Normalized confusion matrix', cmap=cm_cmap)
    plt.show()
    
    # Classification report
    print('-------------------------')
    print('| Classification Report |')
    print('-------------------------')
    classification_report = metrics.classification_report(y_test, y_pred)
    results['classification_report'] = classification_report
    print(classification_report)
    
    results['model'] = model
    return results

def print_grid_search_attributes(model):
    print('--------------------------')
    print('|      Best Estimator     |')
    print('--------------------------')
    print('\n\t{}\n'.format(model.best_estimator_))

    print('--------------------------')
    print('|     Best parameters     |')
    print('--------------------------')
    print('\tParameters of best estimator : \n\n\t{}\n'.format(model.best_params_))

    print('---------------------------------')
    print('|   No of CrossValidation sets   |')
    print('--------------------------------')
    print('\n\tTotal number of cross validation sets: {}\n'.format(model.n_splits_))

    print('--------------------------')
    print('|        Best Score       |')
    print('--------------------------')
    print('\n\tAverage Cross Validate scores of best estimator : \n\n\t{}\n'.format(model.best_score_))

#%%
# -------------------------------------------------------------------------
# Model 1: Logistic Regression with GridSearchCV
# -------------------------------------------------------------------------
print("Running Logistic Regression...")

# Added solver='liblinear' to prevent crashes with 'l1' penalty in modern scikit-learn
parameters = {'C': [0.01, 0.1, 1, 10, 20, 30], 'penalty': ['l2', 'l1']}
log_reg = LogisticRegression(solver='liblinear', max_iter=1000)
log_reg_grid = GridSearchCV(log_reg, param_grid=parameters, cv=3, verbose=1, n_jobs=-1)

log_reg_grid_results = perform_model(log_reg_grid, X_train, y_train, X_test, y_test, class_labels=labels)

print_grid_search_attributes(log_reg_grid_results['model'])

#%%
# -------------------------------------------------------------------------
# Model 2: Linear SVC
# -------------------------------------------------------------------------
print("Running Linear SVC...")
from sklearn.svm import LinearSVC

parameters = {'C': [0.125, 0.5, 1, 2, 8, 16]}
# Added dual=False to prevent warnings in modern scikit-learn
lr_svc = LinearSVC(tol=0.00005, dual=False)
lr_svc_grid = GridSearchCV(lr_svc, param_grid=parameters, n_jobs=-1, verbose=1, cv=3)
lr_svc_grid_results = perform_model(lr_svc_grid, X_train, y_train, X_test, y_test, class_labels=labels)

print_grid_search_attributes(lr_svc_grid_results['model'])

#%%
# -------------------------------------------------------------------------
# Model 3: Kernel SVM (RBF)
# -------------------------------------------------------------------------
print("Running RBF SVM...")
from sklearn.svm import SVC

parameters = {'C': [2, 8, 16], 'gamma': [0.0078125, 0.125, 2]}
rbf_svm = SVC(kernel='rbf')
rbf_svm_grid = GridSearchCV(rbf_svm, param_grid=parameters, n_jobs=-1, cv=3)
rbf_svm_grid_results = perform_model(rbf_svm_grid, X_train, y_train, X_test, y_test, class_labels=labels)

print_grid_search_attributes(rbf_svm_grid_results['model'])

#%%
# -------------------------------------------------------------------------
# Model 4: Decision Tree
# -------------------------------------------------------------------------
print("Running Decision Tree...")
from sklearn.tree import DecisionTreeClassifier

parameters = {'max_depth': np.arange(3, 10, 2)}
dt = DecisionTreeClassifier()
dt_grid = GridSearchCV(dt, param_grid=parameters, n_jobs=-1, cv=3)
dt_grid_results = perform_model(dt_grid, X_train, y_train, X_test, y_test, class_labels=labels)

print_grid_search_attributes(dt_grid_results['model'])

#%%
# -------------------------------------------------------------------------
# Model 5: Random Forest
# -------------------------------------------------------------------------
print("Running Random Forest...")
from sklearn.ensemble import RandomForestClassifier

parameters = {'n_estimators': np.arange(10, 201, 20), 'max_depth': np.arange(3, 15, 2)}
rfc = RandomForestClassifier()
rfc_grid = GridSearchCV(rfc, param_grid=parameters, n_jobs=-1, cv=3)
rfc_grid_results = perform_model(rfc_grid, X_train, y_train, X_test, y_test, class_labels=labels)

print_grid_search_attributes(rfc_grid_results['model'])

#%%
'''# -------------------------------------------------------------------------
# Model 6: Gradient Boosting
# -------------------------------------------------------------------------
print("Running Gradient Boosting...")
from sklearn.ensemble import GradientBoostingClassifier

parameters = {'max_depth': np.arange(5, 8, 1), 'n_estimators': np.arange(130, 170, 10)}
gbdt = GradientBoostingClassifier()
gbdt_grid = GridSearchCV(gbdt, param_grid=parameters, n_jobs=-1, cv=3)
gbdt_grid_results = perform_model(gbdt_grid, X_train, y_train, X_test, y_test, class_labels=labels)

print_grid_search_attributes(gbdt_grid_results['model'])
'''
#%%
# -------------------------------------------------------------------------
# Summary of Classical Models
# -------------------------------------------------------------------------
print('\n                     Accuracy     Error')
print('                     ----------   --------')
print('Logistic Regression : {:.04}%       {:.04}%'.format(log_reg_grid_results['accuracy'] * 100, 100 - (log_reg_grid_results['accuracy'] * 100)))
print('Linear SVC          : {:.04}%       {:.04}% '.format(lr_svc_grid_results['accuracy'] * 100, 100 - (lr_svc_grid_results['accuracy'] * 100)))
print('rbf SVM classifier  : {:.04}%      {:.04}% '.format(rbf_svm_grid_results['accuracy'] * 100, 100 - (rbf_svm_grid_results['accuracy'] * 100)))
print('DecisionTree        : {:.04}%      {:.04}% '.format(dt_grid_results['accuracy'] * 100, 100 - (dt_grid_results['accuracy'] * 100)))
print('Random Forest       : {:.04}%      {:.04}% '.format(rfc_grid_results['accuracy'] * 100, 100 - (rfc_grid_results['accuracy'] * 100)))
# Corrected the reference bug: used gbdt_grid_results instead of rfc_grid_results
#print('GradientBoosting DT : {:.04}%      {:.04}% '.format(gbdt_grid_results['accuracy'] * 100, 100 - (gbdt_grid_results['accuracy'] * 100)))

#%%
# -------------------------------------------------------------------------
# Deep Learning: Data Loading (Raw Inertial Signals)
# -------------------------------------------------------------------------
print("\n--- Starting Deep Learning Segment ---")

# Data directory based on your local setup
DATADIR = "C:/Users/Shishir/pythonRepo/HAR/human+activity+recognition+using+smartphones/UCI HAR Dataset/UCI HAR Dataset"

# Raw data signals
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z"
]

def _read_csv_raw(filename):
    return pd.read_csv(filename, sep='\s+', header=None)

def load_signals(subset):
    signals_data = []
    for signal in SIGNALS:
        filename = f'{DATADIR}/{subset}/Inertial Signals/{signal}_{subset}.txt'
        # Modernized: Replaced deprecated .as_matrix() with .to_numpy()
        signals_data.append(_read_csv_raw(filename).to_numpy()) 

    # Transpose is used to change the dimensionality of the output.
    # Resultant shape is (samples, 128 timesteps, 9 signals)
    return np.transpose(signals_data, (1, 2, 0))

def load_y_raw(subset):
    filename = f'{DATADIR}/{subset}/y_{subset}.txt'
    y = _read_csv_raw(filename)[0]
    # Modernized: Replaced deprecated .as_matrix() with .to_numpy()
    return pd.get_dummies(y).to_numpy()

def load_data_raw():
    print("Loading raw time-series data... This may take a few seconds.")
    X_train_raw, X_test_raw = load_signals('train'), load_signals('test')
    y_train_raw, y_test_raw = load_y_raw('train'), load_y_raw('test')
    return X_train_raw, X_test_raw, y_train_raw, y_test_raw

# Load the train and test data
X_train_dl, X_test_dl, Y_train_dl, Y_test_dl = load_data_raw()

timesteps = len(X_train_dl[0])
input_dim = len(X_train_dl[0][0])
n_classes = len(Y_train_dl[0])

print(f"X_train shape: {X_train_dl.shape} - (samples, timesteps, signals)")
print(f"Y_train shape: {Y_train_dl.shape} - One-hot encoded")

#%%
# -------------------------------------------------------------------------
# Deep Learning: LSTM Architecture (TensorFlow 2.x)
# -------------------------------------------------------------------------
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Modernized: TF 2.x syntax for setting seeds
tf.random.set_seed(42)
np.random.seed(42)

epochs = 30
batch_size = 16
n_hidden = 32

print("\nBuilding LSTM Model...")
model = Sequential()

# Configuring the parameters
model.add(LSTM(n_hidden, input_shape=(timesteps, input_dim)))
model.add(Dropout(0.5))

# Modernized: Changed 'sigmoid' to 'softmax' for multi-class classification
model.add(Dense(n_classes, activation='softmax'))

model.summary()

# Compiling the model
model.compile(loss='categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])

# %%
# -------------------------------------------------------------------------
# Deep Learning: Training Execution
# -------------------------------------------------------------------------
print("\nTraining the LSTM network...")
print(f"Training configuration: {epochs} epochs | Batch Size: {batch_size}")

# Train the model and log progress
history = model.fit(
    X_train_dl,
    Y_train_dl,
    batch_size=batch_size,
    validation_data=(X_test_dl, Y_test_dl),
    epochs=epochs
)

# %%
# -------------------------------------------------------------------------
# Deep Learning: Model Evaluation
# -------------------------------------------------------------------------
print("\nEvaluating LSTM performance on test data...")

# Evaluate test loss and accuracy
score = model.evaluate(X_test_dl, Y_test_dl, verbose=0)
print('---------------------')
print('|    LSTM Results    |')
print('---------------------')
print(f'Test Loss     : {score[0]:.4f}')
print(f'Test Accuracy : {score[1]*100:.2f}%')

# Activities dictionary mapping for the deep learning crosstab matrix
ACTIVITIES_DL = {
    0: 'WALKING',
    1: 'WALKING_UPSTAIRS',
    2: 'WALKING_DOWNSTAIRS',
    3: 'SITTING',
    4: 'STANDING',
    5: 'LAYING',
}

def generate_dl_crosstab(Y_true, Y_pred):
    """
    Generates a clean text-based confusion matrix by mapping 
    one-hot encoded array maximum positions back to text labels.
    """
    true_labels = pd.Series([ACTIVITIES_DL[y] for y in np.argmax(Y_true, axis=1)])
    pred_labels = pd.Series([ACTIVITIES_DL[y] for y in np.argmax(Y_pred, axis=1)])

    return pd.crosstab(true_labels, pred_labels, rownames=['True'], colnames=['Pred'])

print('\n------------------------')
print('| DL Confusion Matrix  |')
print('\n------------------------')
# Generate predictions (returns probability distributions)
raw_predictions = model.predict(X_test_dl)
print(generate_dl_crosstab(Y_test_dl, raw_predictions))


# %%
# -------------------------------------------------------------------------
# Deep Learning: CNN-LSTM Architecture (TensorFlow 2.x)
# -------------------------------------------------------------------------
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D
tf.random.set_seed(42)
np.random.seed(42)

epochs = 30
batch_size = 16

print("\nBuilding Improved CNN-LSTM Model...")
model = Sequential()

# 1. CNN Feature Extraction
model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(timesteps, input_dim)))
model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
model.add(Dropout(0.5))
model.add(MaxPooling1D(pool_size=2))

# 2. LSTM Sequence Learning
model.add(LSTM(32))
model.add(Dropout(0.5))

# 3. Output Classification
model.add(Dense(n_classes, activation='softmax'))

model.summary()

# Changed optimizer to 'adam' as it often performs better with CNN-LSTM hybrids
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# %%
# -------------------------------------------------------------------------
# Deep Learning: Training Execution
# -------------------------------------------------------------------------
print("\nTraining the CNN-LSTM network...")
print(f"Training configuration: {epochs} epochs | Batch Size: {batch_size}")

history = model.fit(
    X_train_dl,
    Y_train_dl,
    batch_size=batch_size,
    validation_data=(X_test_dl, Y_test_dl),
    epochs=epochs
)

# %%
# -------------------------------------------------------------------------
# Deep Learning: Model Evaluation
# -------------------------------------------------------------------------
print("\nEvaluating CNN-LSTM performance on test data...")

score = model.evaluate(X_test_dl, Y_test_dl, verbose=0)
print('-------------------------')
print('|   CNN-LSTM Results    |')
print('-------------------------')
print(f'Test Loss     : {score[0]:.4f}')
print(f'Test Accuracy : {score[1]*100:.2f}%')

ACTIVITIES_DL = {
    0: 'WALKING',
    1: 'WALKING_UPSTAIRS',
    2: 'WALKING_DOWNSTAIRS',
    3: 'SITTING',
    4: 'STANDING',
    5: 'LAYING',
}

def generate_dl_crosstab(Y_true, Y_pred):
    true_labels = pd.Series([ACTIVITIES_DL[y] for y in np.argmax(Y_true, axis=1)])
    pred_labels = pd.Series([ACTIVITIES_DL[y] for y in np.argmax(Y_pred, axis=1)])
    return pd.crosstab(true_labels, pred_labels, rownames=['True'], colnames=['Pred'])

print('\n------------------------')
print('| DL Confusion Matrix  |')
print('\n------------------------')
raw_predictions = model.predict(X_test_dl)
print(generate_dl_crosstab(Y_test_dl, raw_predictions))
# %%
