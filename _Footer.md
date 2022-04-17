   
# Libraries
from keras.datasets import cifar10
from keras.utils import np_utils
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation

def save_history(history, result_file):
    loss = history.history['loss']
    acc = history.history['accuracy']
    val_loss = history.history['val_loss']
    val_acc = history.history['val_accuracy']
    nb_epoch = len(acc)

    with open(result_file, "w") as fp:
        fp.write("epoch\tloss\tacc\tval_loss\tval_acc\n")
        for i in range(nb_epoch):
            fp.write("%d\t%f\t%f\t%f\t%f\n" %
                     (i, loss[i], acc[i], val_loss[i], val_acc[i]))





# CIFAR_10 is a set of 60K images, 32x32 pixels on 3 channels
INPUT_SHAPE = (32, 32, 3)  # for tensorflow as backend
#INPUT_SHAPE = (3, 32, 32) # for theano as backend
BATCH_SIZE = 256
EPOCHS = 30
CLASSES = 10

#load dataset
(X_train, Y_train), (X_test, Y_test) = cifar10.load_data()
print('X_train shape: ', X_train.shape)
print('Y_train shape: ', Y_train.shape)
print('X_test shape: ', X_test.shape)
print('Y_test shape: ', Y_test.shape)

# Convert to categorical
Y_train = np_utils.to_categorical(Y_train, CLASSES)
Y_test = np_utils.to_categorical(Y_test, CLASSES)

# Normalization
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')
X_train /= 255
X_test /= 255

# Define model
def model(input_shape, num_classes):
    X_input = Input(input_shape)
    
    X = Conv2D(32, (3,3), padding='same')(X_input)  ## Conv_1
    X = Activation('relu')(X)
    X = MaxPooling2D(pool_size=(2,2))(X)
    X = Dropout(0.25)(X)
    
    X = Conv2D(64, (3,3), padding='same')(X)        ## Conv_2
    X = Activation('relu')(X)
    X = MaxPooling2D(pool_size=(2,2))(X)
    X = Dropout(0.25)(X)

      
    X = Flatten()(X)                        ## Flatteren
    X = Dense(128)(X)                       ## Fully Connectted_1
    X = Activation('relu')(X)               
    X = Dropout(0.5)(X)
    
    X = Dense(num_classes)(X)                  ## Output_Layer for 10 Classes
    X = Activation('softmax')(X)
    
    model = Model(inputs=X_input, outputs=X)
    
    return model

model = model(INPUT_SHAPE, CLASSES)
model.summary()

# Train model
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
history = model.fit(X_train, Y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, validation_split=0.2)
save_history(history, 'f:\\testhistor.txt')
# Evaluate model
score = model.evaluate(X_test, Y_test, batch_size=BATCH_SIZE)
print('Test score: ', score[0])
print('Test accuracy: ', score[1])

# Save model
model_json = model.to_json()
open('cifar10_network.json', 'w').write(model_json)
model.save_weights('cifar10_weights.h5', overwrite=True)


# List data in history
history_data = history.history.keys()
print(history_data)