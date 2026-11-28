import gc
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import StratifiedKFold


def _import_keras():
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.models import load_model
    from tensorflow.keras.optimizers import Adam
    try:
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
    except ImportError:
        from keras.src.legacy.preprocessing.image import ImageDataGenerator
    return (ImageDataGenerator, preprocess_input, VGG16, layers, models,
            EarlyStopping, load_model, Adam)


def build_model(IMG_SIZE):
    """Build VGG16 classifier."""
    _, _, VGG16, layers, models, _, _, _ = _import_keras()
    base_model = VGG16(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model.trainable = True

    return models.Sequential([
        base_model,
        layers.Flatten(),
        layers.Dense(50, activation='relu'),
        layers.Dense(20, activation='relu'),
        layers.Dense(2, activation='softmax'),
    ])


# Backward-compatible alias
model = build_model


def main():
    (ImageDataGenerator, preprocess_input, _, _, _,
     EarlyStopping, load_model, Adam) = _import_keras()

    IMG_SIZE = 224
    batch_size = 16
    directory = os.path.join("Train_model")
    csv_path = os.path.join("Train_model", "dolphin_signal_train.csv")

    train_data = pd.read_csv(csv_path)
    train_data = train_data.sample(frac=1, random_state=2).reset_index()  # shuffle data
    train_data = train_data.astype({"labels": str})
    labels = train_data['labels']

    skf = StratifiedKFold(n_splits=5, random_state=7, shuffle=True)
    idg = ImageDataGenerator(preprocessing_function=preprocess_input)

    os.makedirs("models", exist_ok=True)
    os.makedirs("figs", exist_ok=True)
    model_path = os.path.join("models", "model_vgg.h5")

    fpr_plot_list = []
    tpr_plot_list = []
    label_plot_list = []

    first_run = True
    list_loss = []
    list_acc = []
    tprs = []
    mean_fpr = np.linspace(0, 1, 100)

    counter = 1
    for train_idx, val_idx in skf.split(train_data, labels):
        training_data = train_data.iloc[train_idx]
        validation_data = train_data.iloc[val_idx]

        del train_idx, val_idx
        gc.collect()

        train_data_generator = idg.flow_from_dataframe(
            dataframe=training_data,
            directory=directory,
            x_col='file_names',
            y_col='labels',
            batch_size=batch_size,
            seed=None,
            shuffle=False,
            class_mode='categorical',
            classes=["0", "1"],
            color_mode="rgb",
            target_size=(IMG_SIZE, IMG_SIZE),
        )

        valid_data_generator = idg.flow_from_dataframe(
            dataframe=validation_data,
            directory=directory,
            x_col='file_names',
            y_col='labels',
            batch_size=batch_size,
            seed=None,
            shuffle=False,
            class_mode='categorical',
            classes=["0", "1"],
            color_mode="rgb",
            target_size=(IMG_SIZE, IMG_SIZE),
        )

        if first_run:
            clf = build_model(IMG_SIZE)
            first_run = False
        else:
            clf = load_model(model_path)

        optimizer = Adam(learning_rate=0.00001, beta_1=0.9, beta_2=0.999, epsilon=1e-7, amsgrad=False, name='Adam')
        clf.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy'],
        )

        es = EarlyStopping(monitor='val_loss', mode='min', patience=15, restore_best_weights=True)
        history = clf.fit(
            train_data_generator,
            epochs=100,
            validation_data=valid_data_generator,
            batch_size=batch_size,
            callbacks=[es],
        )

        # summarize history for loss
        plt.figure()
        plt.plot(history.history['loss'])
        plt.plot(history.history['val_loss'])
        title = f"model loss {counter}"
        plt.title(title)
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.legend(['train', 'val'], loc='upper left')
        plt.savefig(os.path.join("figs", f"{title}.fold.png"))
        plt.close()

        # summarize history for acc
        plt.figure()
        plt.plot(history.history['accuracy'])
        plt.plot(history.history['val_accuracy'])
        title = f"model accuracy {counter}"
        plt.title(title)
        plt.ylabel('accuracy')
        plt.xlabel('epoch')
        plt.legend(['train', 'val'], loc='upper left')
        plt.savefig(os.path.join("figs", f"{title}.fold.png"))
        plt.close()

        loss, acc = clf.evaluate(valid_data_generator, verbose=2)
        list_loss.append(loss)
        list_acc.append(acc)

        predictions = np.array(clf.predict(valid_data_generator))
        fpr, tpr, _ = roc_curve(validation_data["labels"].astype(int), predictions[:, 1], pos_label=1)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0
        tprs.append(interp_tpr)
        roc_auc = auc(fpr, tpr)

        fpr_plot_list.append(fpr)
        tpr_plot_list.append(tpr)
        label_plot_list.append(f'ROC fold {counter} (AUC = {roc_auc:0.2f})')

        clf.save(model_path)

        counter += 1
        del training_data, validation_data
        gc.collect()

    avg_loss = sum(list_loss) / len(list_loss)
    avg_acc = sum(list_acc) / len(list_acc)
    print("avg loss:", str(avg_loss), "avg acc:", avg_acc)

    plt.figure()
    for i in range(len(tpr_plot_list)):
        plt.plot(fpr_plot_list[i], tpr_plot_list[i], lw=2, alpha=0.3, label=label_plot_list[i])

    plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='black')
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1
    mean_auc = auc(mean_fpr, mean_tpr)
    plt.plot(mean_fpr, mean_tpr, color='blue', label=r'Mean ROC (AUC = %0.2f )' % (mean_auc), lw=2, alpha=1)

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join("figs", "avg_roc_vgg.png"))
    plt.close()


if __name__ == "__main__":
    main()