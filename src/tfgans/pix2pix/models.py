# -*- coding: utf-8 -*-
"""
Created on Wed Aug 23 13:02:22 2023

@author: Mmr Sagr
PhD Researcher | MPI-NAT Goettingen, Germany

"""

# importing necessary libraries 
import os
import h5py
import numpy as np
from tqdm import tqdm
from datetime import datetime

# importing tensorflow and keras
import tensorflow as tf

from keras.optimizers import Adam
from keras.initializers import RandomNormal
from keras.models import Model
from keras.layers import Input, Conv2D, Conv2DTranspose, Concatenate
from keras.layers import Conv3D, Conv3DTranspose
from keras.layers import Activation, LeakyReLU
from keras.layers import BatchNormalization, Dropout

from tfgans.pix2pix import model_utils as mu

# building the discriminator model 
def build_discriminator(src_shape, tar_shape, optimizer=Adam, lr=0.0002, beta1=0.5, 
                        loss='binary_crossentropy', loss_weights=[0.5], metrics=None):
    """
    Build and compile a discriminator model for use in image-to-image translation
    using the PatchGAN architecture.

    Args:
        src_shape (tuple): Shape of the source image/volume (height, width, (depth-if 3D), channels).
        tar_shape (tuple): Shape of the target image/volume (height, width, (depth-if 3D), channels).
        opt (Optimizer, optional): The optimizer class to use for compiling the model. 
        Default is Adam.
        lr (float, optional): Learning rate for the optimizer. Default is 0.0002.
        beta1 (float, optional): Exponential decay rate for the first moment 
        estimates in Adam optimizer. Default is 0.5.
        loss (str, optional): Loss function to be used for training.
        Default is 'binary_crossentropy'.
        loss_weights (list, optional): List of loss weights. Default is [0.5].

    Returns:
        keras.models.Model: Compiled discriminator model.
    """   
  
    if len(src_shape) == 3:
        # Use Conv2D for 2D image data
        conv_layer = Conv2D
        kernel_size = (4, 4)
        strides = (2, 2)
    elif len(src_shape) == 4:
        # Use Conv3D for 3D volumetric data
        conv_layer = Conv3D
        kernel_size = (4, 4, 4)
        strides = (2, 2, 2)
    else:
        raise ValueError("Input shape length should be 3 (2D image) or 4 (3D volumetric data).")
    
    # weight initialization according to the original pix2pix paper
    init = RandomNormal(stddev=0.02)
    
    src_input = Input(shape=src_shape)
    tar_input = Input(shape=tar_shape)
    
    #concatenate
    merge = Concatenate()([src_input, tar_input])
     
    d = conv_layer(64, kernel_size=kernel_size, strides=strides, padding='same', 
               kernel_initializer=init)(merge)
    d = LeakyReLU(alpha=0.2)(d)
    
    d = conv_layer(128, kernel_size=kernel_size, strides=strides, padding='same', 
               kernel_initializer=init)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(alpha=0.2)(d)
    
    d = conv_layer(256, kernel_size=kernel_size, strides=strides, padding='same', 
               kernel_initializer=init)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(alpha=0.2)(d)
    
    d = conv_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
               kernel_initializer=init)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(alpha=0.2)(d)
    
    
    d = conv_layer(1, kernel_size=kernel_size, padding='same', 
               kernel_initializer=init)(d)
    patch_out = Activation('sigmoid')(d)
    # the reason there is no flatten and Dense layer at the end is because the original paper uses the 
    # patchGAN loss. So there is not a single error rather an array of error for each patch. 
    
    # define model
    model = Model([src_input, tar_input], patch_out)
    
    # compile model
    opt = optimizer(learning_rate=lr, beta_1=beta1)
    model.compile(loss=loss, optimizer=opt, loss_weights=loss_weights, metrics=metrics)
    return model
    


# Generator model 
def build_generator(input_shape, output_channel=None):
    """
    Build a generator model for image-to-image translation using the U-Net architecture.

    Args:
        input_shape (tuple): Shape of the input images (height, width, channels).
        output_channel (int, optional): Number of channels for the generated image.
        Default is None. Takes from channel from input shape. This is usefull when the 
        input and the generated output does not have the same channel number.
        For example input is a grayscale image with 1 channel but output is a color 
        image with 3 channels. 

    Returns:
        keras.models.Model: Generator model.
    """
    if len(input_shape) == 3:
        # Use Conv2D for 2D image data
        conv_layer = Conv2D
        convTranspose_layer = Conv2DTranspose
        kernel_size = (4, 4)
        strides = (2, 2)
    elif len(input_shape) == 4:
        # Use Conv3D for 3D volumetric data
        conv_layer = Conv3D
        convTranspose_layer = Conv3DTranspose
        kernel_size = (4, 4, 4)
        strides = (2, 2, 2)
    else:
        raise ValueError("Input shape length should be 3 (2D image) or 4 (3D volumetric data).")
    
    
    if output_channel is None:
        channel = input_shape[-1]
    else:
        channel = output_channel
    
    init = RandomNormal(stddev=0.02)
    
    input_img = Input(shape=input_shape)
    
    # encoder block
    e1 = conv_layer(64, kernel_size=kernel_size, strides=strides, padding='same', 
                kernel_initializer=init)(input_img)
    e1 = LeakyReLU(alpha=0.2)(e1)
    
    e2 = conv_layer(128, kernel_size=kernel_size, strides=strides, padding='same', 
                kernel_initializer=init)(e1)
    e2 = BatchNormalization()(e2, training=True)
    e2 = LeakyReLU(alpha=0.2)(e2)
    
    e3 = conv_layer(256, kernel_size=kernel_size, strides=strides, padding='same', 
                kernel_initializer=init)(e2)
    e3 = BatchNormalization()(e3, training=True)
    e3 = LeakyReLU(alpha=0.2)(e3)
    
    e4 = conv_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                kernel_initializer=init)(e3)
    e4 = BatchNormalization()(e4, training=True)
    e4 = LeakyReLU(alpha=0.2)(e4)
    
    e5 = conv_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                kernel_initializer=init)(e4)
    e5 = BatchNormalization()(e5, training=True)
    e5 = LeakyReLU(alpha=0.2)(e5)
    
    e6 = conv_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                kernel_initializer=init)(e5)
    e6 = BatchNormalization()(e6, training=True)
    e6 = LeakyReLU(alpha=0.2)(e6)
    
    e7 = conv_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                kernel_initializer=init)(e6)
    e7 = BatchNormalization()(e7, training=True)
    e7 = LeakyReLU(alpha=0.2)(e7)
    
    # bottleneck, no batch norm and relu
    b = conv_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
               kernel_initializer=init)(e7)
    b = Activation('relu')(b)
    
    # decoder block
    d1 = convTranspose_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                         kernel_initializer=init)(b)
    d1 = BatchNormalization()(d1, training=True)
    d1 = Dropout(0.5)(d1, training=True)
    d1 = Concatenate()([d1, e7])
    d1 = Activation('relu')(d1)
    
    d2 = convTranspose_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                         kernel_initializer=init)(d1)
    d2 = BatchNormalization()(d2, training=True)
    d2 = Dropout(0.5)(d2, training=True)
    d2 = Concatenate()([d2, e6])
    d2 = Activation('relu')(d2)
    
    d3 = convTranspose_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                         kernel_initializer=init)(d2)
    d3 = BatchNormalization()(d3, training=True)
    d3 = Dropout(0.5)(d3, training=True)
    d3 = Concatenate()([d3, e5])
    d3 = Activation('relu')(d3)
    
    d4 = convTranspose_layer(512, kernel_size=kernel_size, strides=strides, padding='same', 
                         kernel_initializer=init)(d3)
    d4 = BatchNormalization()(d4, training=True)
    d4 = Concatenate()([d4, e4])
    d4 = Activation('relu')(d4)
    
    d5 = convTranspose_layer(256, kernel_size=kernel_size, strides=strides, padding='same', 
                         kernel_initializer=init)(d4)
    d5 = BatchNormalization()(d5, training=True)
    d5 = Concatenate()([d5, e3])
    d5 = Activation('relu')(d5)
    
    d6 = convTranspose_layer(128, kernel_size=kernel_size, strides=strides, padding='same', 
                         kernel_initializer=init)(d5)
    d6 = BatchNormalization()(d6, training=True)
    d6 = Concatenate()([d6, e2])
    d6 = Activation('relu')(d6)
    
    d7 = convTranspose_layer(64, kernel_size=kernel_size, strides=strides, padding='same', 
                         kernel_initializer=init)(d6)
    d7 = BatchNormalization()(d7, training=True)
    d7 = Concatenate()([d7, e1])
    d7 = Activation('relu')(d7)
    
    
    g = convTranspose_layer(channel, kernel_size=kernel_size, strides=strides, padding='same', 
                        kernel_initializer=init)(d7) #Modified 
    out_image = Activation('tanh')(g)  #Generates images in the range -1 to 1. So change inputs also to -1 to 1
    # define model
    model = Model(input_img, out_image)
    return model


# building combined model
def build_pix2pix(generator, discriminator, opt=Adam, lr=0.0002, beta1=0.5,
                   loss=['binary_crossentropy', 'mae'], loss_weights=[1,100]):
    """
    Build a combined Pix2Pix model that consists of a generator and discriminator 
    for image-to-image translation.

    Args:
        generator (keras.models.Model): The generator model.
        discriminator (keras.models.Model): The discriminator model.
        opt (Optimizer, optional): The optimizer class to use for compiling 
        the model. Default is Adam.
        lr (float, optional): Learning rate for the optimizer. 
        Default is 0.0002.
        beta1 (float, optional): Exponential decay rate for the first moment 
        estimates in Adam optimizer. Default is 0.5.
        loss (list, optional): List of loss functions to be used for training. 
        Default is ['binary_crossentropy', 'mae'].
        loss_weights (list, optional): List of loss weights. 
        Default is [1, 100].

    Returns:
        keras.models.Model: Combined Pix2Pix model.
    """
    
    # Keras (2.15) trains the standalone discriminator with its compiled trainable layers. 
    # Creating Adam's slots for those weights before freezing layers here.
    dis_optimizer = getattr(discriminator, 'optimizer', None)
    if hasattr(dis_optimizer, 'build'):
        with discriminator.distribute_strategy.scope():
            dis_optimizer.build(discriminator.trainable_variables)

    for layer in discriminator.layers:
        if not isinstance(layer, BatchNormalization):
            layer.trainable = False
            
    # source image
    src_img = Input(shape=generator.input_shape[1:])
    
    # connect the source input to the generator input
    gen_out = generator(src_img)
    
    # connect the source input and generator output to the discriminator input
    dis_out = discriminator([src_img, gen_out])
    
    # definge the model
    model = Model(src_img, [dis_out, gen_out])
    
    opt = Adam(learning_rate=lr, beta_1=beta1)
    model.compile(loss=loss, optimizer=opt, loss_weights=loss_weights)
    
    return model



def _save_checkpoint(cgan, output_folder, completed_epochs, batch_size, data_size):
    # The combined Keras model contains both networks and their compiled optimizers.
    checkpoint = os.path.join(output_folder, 'checkpoint.weights.h5')
    temporary = os.path.join(output_folder, 'checkpoint.tmp.weights.h5')
    cgan.save_weights(temporary)
    with h5py.File(temporary, 'r+') as weights:
        weights.attrs['completed_epochs'] = completed_epochs
        weights.attrs['batch_size'] = batch_size
        weights.attrs['data_size'] = data_size
    os.replace(temporary, checkpoint)


def _restore_checkpoint(cgan, output_folder, batch_size, data_size):
    checkpoint = os.path.join(output_folder, 'checkpoint.weights.h5')
    with h5py.File(checkpoint, 'r') as weights:
        if weights.attrs['batch_size'] != batch_size or weights.attrs['data_size'] != data_size:
            raise ValueError('Resume with the original batch size and dataset.')
        completed_epochs = int(weights.attrs['completed_epochs'])

    # Fresh Adam optimizers need their slot variables before Keras loads the weights.
    with cgan.distribute_strategy.scope():
        cgan.optimizer.build(cgan.trainable_variables)
    cgan.load_weights(checkpoint)
    return completed_epochs


def train_pix2pix(gen, dis, cgan, src_data, tar_data, batch_size=1, epochs=10,
                   summary_interval=10, name='pix2pix', checkpoint_interval=1,
                   resume_from=None, **eval_kwargs):
    """
   Train a Pix2Pix model.

   Args:
       gen (keras.models.Model): The generator model.
       dis (keras.models.Model): The discriminator model.
       cgan (keras.models.Model): The conditional GAN model.
       src_data (numpy.ndarray): The source dataset.
       tar_data (numpy.ndarray): The target dataset.
       batch_size (int, optional): The batch size for training (default is 1).
       epochs (int, optional): The number of training epochs (default is 10).
       summary_interval (int, optional): The interval for summarizing model performance (default is 10).
       name (str, optional): The name of the model (default is 'pix2pix'). Relative path supported.
       checkpoint_interval (int): Save training state every this many epochs and at the final epoch.
       resume_from (str or Path, optional): Existing run folder. Rebuild the same models
           and pass the same paired dataset and batch size. epochs is the total target.

   Returns:
       None
   """
    if not isinstance(checkpoint_interval, (int, np.integer)) or checkpoint_interval < 1:
        raise ValueError('checkpoint_interval must be a positive number of epochs.')
    if batch_size < 1 or len(src_data) < batch_size or len(src_data) != len(tar_data):
        raise ValueError('Provide paired datasets with at least one full batch.')

    completed_epochs = 0
    if resume_from is None:
        curr_time = datetime.now().strftime('%Y%m%d%H%M')
        output_folder = f'{name}_{curr_time}'
        os.makedirs(output_folder)
    else:
        output_folder = os.fspath(resume_from)
        completed_epochs = _restore_checkpoint(cgan, output_folder, batch_size, len(src_data))
        if completed_epochs >= epochs:
            print(f'Checkpoint already contains {completed_epochs} completed epochs.')
            return

    print(f'Pix2pix run folder: {output_folder}', flush=True)
    log_fileName = os.path.join(output_folder, 'training_log.txt')
    with open(log_fileName, 'a') as log_file:
        if resume_from is not None:
            log_file.write(f'\nResuming after checkpoint epoch {completed_epochs}\n')
        log_file.write(f'batch size={batch_size}\n')
        log_file.write(f'epochs={epochs}\n')
        log_file.write(f'summary interval={summary_interval}\n')
        log_file.write(f'data size={len(src_data)}\n')
        log_file.write('\n')

        # output patch shape of the patchGAN discriminator
        patch_size = dis.output_shape[1:]

        batch_per_epoch = int(len(src_data) / batch_size)

        train_iterations = batch_per_epoch * epochs

        start_time = datetime.now()

        start_step = completed_epochs * batch_per_epoch
        for step in tqdm(range(start_step, train_iterations), initial=start_step, total=train_iterations):
            idx = np.random.randint(0, src_data.shape[0], batch_size)
            X_src = src_data[idx]
            X_tar = tar_data[idx]
            y_real = np.ones(shape=(batch_size, *patch_size))

            #train on real sample
            d_real = dis.train_on_batch([X_src, X_tar], y_real, return_dict=True)
            #train on fake sample
            X_tar_fake, y_fake = mu.generate_fake_samples(gen, X_src, patch_size)

            d_fake = dis.train_on_batch([X_src, X_tar_fake], y_fake, return_dict=True)

            # update the generator model
            g_loss, _, _ = cgan.train_on_batch(X_src, [y_real, X_tar])


            # tracking the model train loss
            log_message = (f'Epoch> {int(step/batch_per_epoch) +1}/{epochs} > Ite> {step+1}> '
                  f'dis_real:[{",".join([f"{key}={value:.5f}" for key, value in d_real.items()])}]> '
                  f'dis_fake:[{",".join([f"{key}={value:.5f}" for key, value in d_fake.items()])}]> '
                  f'gen_loss:[{g_loss:.5f}]\n')

            log_file.write(log_message)
            print(log_message)

            if (step + 1) % batch_per_epoch == 0:
                epoch = (step + 1) // batch_per_epoch
                if epoch % checkpoint_interval == 0 or epoch == epochs:
                    log_file.flush()
                    _save_checkpoint(cgan, output_folder, epoch, batch_size, len(src_data))

            #save the model and generated output after defined intervals
            if (step+1) % (batch_per_epoch*summary_interval) == 0:
                mu.evaluate_model_performance(gen, src_data, step+1, name=output_folder, **eval_kwargs)

        end_time = datetime.now()
        # Calculate the time difference
        time_diff = end_time - start_time

        # Extract days, seconds, and microseconds
        days = time_diff.days
        seconds = time_diff.seconds
        microseconds = time_diff.microseconds

        # Convert seconds to hours, minutes, and seconds
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        # Print the time taken for the training
        training_time = f'Training Time: {days} days, {hours} hours, {minutes} minutes, {seconds} seconds, {microseconds} microseconds\n'
        log_file.write('\n')
        log_file.write(training_time)
