# -*- coding: utf-8 -*-
"""
Created on Tue Aug 15 15:51:56 2023

@author: Mmr Sagr
PhD Researcher | MPI-NAT Goettingen, Germany

"""

# importing necessary libraries 
import os
import json
import h5py
import numpy as np
from tqdm import tqdm

from datetime import datetime

# importing tensorflow and keras
import tensorflow as tf

from keras.models import Model
from keras.layers import Input, Conv2D, Conv2DTranspose, LeakyReLU, Activation, Concatenate
from keras.optimizers import Adam 
from keras.initializers import RandomNormal

from tfgans import utils
from tfgans.cycleGAN import model_utils as mu

# building the discriminator model 
def build_discriminator(input_shape, opt=Adam, lr=0.0002, beta1=0.5, 
                        loss='mse', loss_weights=[0.5]):
    """
    Build and compile a discriminator model for a Generative Adversarial 
    Network (GAN).
    
    Args:
        input_shape (tuple): The shape of the input image data (height, width, channels).
        loss (str, optional): The loss function to be used for training. 
        Default is 'mse' (Mean Squared Error).
        opt (Optimizer, optional): The optimizer class to use for compiling the model. 
        Default is Adam.
        lr (float, optional): Learning rate for the optimizer. Default is 0.0002.
        beta1 (float, optional): Exponential decay rate for the first moment 
        estimates in Adam optimizer. Default is 0.5.
        loss_weights (list, optional): List of loss weights. Default is [0.5].
        
    Returns:
        keras.models.Model: Compiled discriminator model.
    """
    # initialization of weights
    init_weights = RandomNormal(stddev=0.02)
    
    input_image = Input(shape=input_shape)
    cnv = Conv2D(filters=64, kernel_size=(4,4), strides=(2,2), padding='same', 
                 kernel_initializer=init_weights)(input_image)
    cnv = LeakyReLU(alpha=0.2)(cnv)
    
    cnv = Conv2D(filters=128, kernel_size=(4,4), strides=(2,2), padding='same', 
                 kernel_initializer=init_weights)(cnv)
    cnv = utils.InstanceNormalization(axis=-1)(cnv)
    cnv = LeakyReLU(alpha=0.2)(cnv)
    
    cnv = Conv2D(filters=256, kernel_size=(4,4), strides=(2,2), padding='same', 
                 kernel_initializer=init_weights)(cnv)
    cnv = utils.InstanceNormalization(axis=-1)(cnv)
    cnv = LeakyReLU(alpha=0.2)(cnv)
    
    # added an extra layer which was not in the original paper.
    cnv = Conv2D(filters=512, kernel_size=(4,4), strides=(2,2), padding='same', 
                 kernel_initializer=init_weights)(cnv)
    cnv = utils.InstanceNormalization(axis=-1)(cnv)
    cnv = LeakyReLU(alpha=0.2)(cnv)
    
    cnv = Conv2D(filters=512, kernel_size=(4,4), padding='same', 
                 kernel_initializer=init_weights)(cnv)
    cnv = utils.InstanceNormalization(axis=-1)(cnv)
    cnv = LeakyReLU(alpha=0.2)(cnv)
    
    output_patch = Conv2D(filters=1, kernel_size=(4,4), padding='same')(cnv)
    
    dis_model = Model(input_image, output_patch)
    
    # compling the model with optimizers and loss
    dis_model.compile(optimizer=opt(learning_rate=lr, beta_1=beta1), 
                      loss=loss, loss_weights=loss_weights)
    
    return dis_model


# defining a resnet block that will be used in the generator model according to 
# the original paper

def resnet_conv_block(filters, input_layer):
    """
    Create a residual block using convolutional layers for a ResNet-like architecture.
    
    Args:
        filters (int): Number of filters in the convolutional layers.
        input_layer (keras.layers.Layer): Input layer to the block.
        
    Returns:
        keras.layers.Layer: Output layer of the residual block.
    """
    # initialization of weights
    init_weights = RandomNormal(stddev=0.02)
    
    # First convolutional layer
    res = Conv2D(filters=filters, kernel_size=(3,3), padding='same', 
                 kernel_initializer=init_weights)(input_layer)
    res = utils.InstanceNormalization(axis=-1)(res)
    res = Activation('relu')(res)
    
    # Second convolutional layer
    res = Conv2D(filters=filters, kernel_size=(3,3), padding='same', 
                 kernel_initializer=init_weights)(res)
    res = utils.InstanceNormalization(axis=-1)(res)
    
    # Concatenate with the input layer
    res = Concatenate()([res, input_layer])
    
    return res

# building generator model 
def build_generator(input_shape, sizeof_resnet_block=9):
    """
    Build and compile a generator model for an image-to-image translation task, 
    using a U-Net architecture with ResNet blocks.

    Args:
        input_shape (tuple): The shape of the input image data (height, width, channels).
        sizeof_resnet_block (int, optional): Number of ResNet blocks to include. 
        Default is 9.

    Returns:
        keras.models.Model: Generator model.
    """
    # initialization of weights
    init_weights = RandomNormal(stddev=0.02)
    
    input_image = Input(shape=input_shape)
    
    # encoder part of the UNet
    encode = Conv2D(filters=64, kernel_size=(7,7), padding='same', 
                    kernel_initializer=init_weights)(input_image)
    encode = utils.InstanceNormalization(axis=-1)(encode)
    encode = Activation('relu')(encode)
    
    encode = Conv2D(filters=128, kernel_size=(3,3), strides=(2,2), padding='same', 
                    kernel_initializer=init_weights)(encode)
    encode = utils.InstanceNormalization(axis=-1)(encode)
    encode = Activation('relu')(encode)
    
    encode = Conv2D(filters=256, kernel_size=(3,3), strides=(2,2), padding='same', 
                    kernel_initializer=init_weights)(encode)
    encode = utils.InstanceNormalization(axis=-1)(encode)
    encode = Activation('relu')(encode)
    
    # resnet blocks
    for i in range(sizeof_resnet_block):
        encode = resnet_conv_block(filters=256, input_layer=encode)
        
    # decoder part of the Unet/autoencoder
    decode = Conv2DTranspose(filters=128, kernel_size=(3,3), strides=(2,2), padding='same', 
                             kernel_initializer=init_weights)(encode)
    decode = utils.InstanceNormalization(axis=-1)(decode)
    decode = Activation('relu')(decode)
    
    decode = Conv2DTranspose(filters=64, kernel_size=(3,3), strides=(2,2), padding='same', 
                             kernel_initializer=init_weights)(decode)
    decode = utils.InstanceNormalization(axis=-1)(decode)
    decode = Activation('relu')(decode)
    
    decode = Conv2DTranspose(filters=input_shape[-1], kernel_size=(3,3), padding='same', 
                             kernel_initializer=init_weights)(decode)
    decode = utils.InstanceNormalization(axis=-1)(decode)
    output_image = Activation('tanh')(decode)
    
    gen_model = Model(input_image, output_image)
    
    return gen_model
    
    
   
# building combined model using 2opasdjfopusiopdfl
def build_cycleGAN(gen1, dis, gen2, input_shape, opt=Adam, lr=0.0002, beta1=0.5,
                   loss=['mse', 'mae', 'mae', 'mae'], loss_weights=[1, 5, 10, 10]):
    """
    Build and compile a CycleGAN model for image-to-image translation with two 
    generators and one discriminator.

    Args:
        gen1 (keras.models.Model): The first generator model.
        dis (keras.models.Model): The discriminator model.
        gen2 (keras.models.Model): The second generator model.
        input_shape (tuple): The shape of the input image data (height, width, channels).
        loss (list, optional): List of loss functions to be used for training. 
        Default is ['mse', 'mae', 'mae', 'mae'].
        opt (Optimizer, optional): The optimizer class to use for compiling the model. 
        Default is Adam.
        lr (float, optional): Learning rate for the optimizer. Default is 0.0002.
        beta1 (float, optional): Exponential decay rate for the first moment 
        estimates in Adam optimizer. Default is 0.5.
        loss_weights (list, optional): List of loss weights. 
        Default is [1, 5, 10, 10].

    Returns:
        keras.models.Model: Compiled CycleGAN model.
    """
    #set the parameters to be trainable for one generator model at a time. 
    # others are kept constant. discriminator model is updated while training 
    gen1.trainable = True
    #
    # Build the standalone discriminator's Adam slots before freezing its weights.
    if hasattr(getattr(dis, 'optimizer', None), 'build'):
        with dis.distribute_strategy.scope():
            dis.optimizer.build(dis.trainable_variables)
    dis.trainable = False
    gen2.trainable = False 
    
    #loss-1 adversarial loss
    input_gen1 = Input(shape=input_shape)
    output_gen1 = gen1(input_gen1)
    output_dis = dis(output_gen1)
    
    #loss-2: identity loss
    input_identity = Input(shape=input_shape)
    output_identity = gen1(input_identity)
    
    #loss-3: cycle loss :forward
    output_forward = gen2(output_gen1)
    
    #loss-4: cycle loss :backward
    output_gen2 = gen2(input_identity)
    output_backward = gen1(output_gen2)
    
    # model with input and output connected
    cycleGAN = Model([input_gen1, input_identity], 
                     [output_dis, output_identity, output_forward, output_backward])
    
    cycleGAN.compile(optimizer=opt(learning_rate=lr, beta_1=beta1), 
                     loss=loss, loss_weights=loss_weights)
    
    # The other composite will change the shared generators' trainable flags.
    # Build this optimizer while its own generator is still trainable.
    if hasattr(cycleGAN.optimizer, 'build'):
        with cycleGAN.distribute_strategy.scope():
            cycleGAN.optimizer.build(cycleGAN.trainable_variables)
    return cycleGAN



def _checkpoint_model(cganA2B, cganB2A):
    # A single Keras weights file can track both composites, their shared
    # generators, the two discriminators and all four compiled optimizers.
    imageA = Input(shape=cganA2B.input_shape[0][1:])
    imageB = Input(shape=cganB2A.input_shape[0][1:])
    outputs = cganA2B([imageA, imageB]) + cganB2A([imageB, imageA])
    return Model([imageA, imageB], outputs)


def _save_checkpoint(model, folder, epoch, batch_size, data_sizes, poolA, poolB):
    temporary = os.path.join(folder, 'checkpoint.tmp.weights.h5')
    model.save_weights(temporary)
    with h5py.File(temporary, 'r+') as weights:
        state = weights.create_group('training_state')
        state.attrs['epoch'] = epoch
        state.attrs['batch_size'] = batch_size
        state.attrs['data_sizes'] = data_sizes
        state.create_dataset('poolA', data=poolA)
        state.create_dataset('poolB', data=poolB)
        # Both minibatch sampling and replay-pool replacement use NumPy.
        kind, keys, position, has_gauss, cached = np.random.get_state()
        state.attrs['numpy_rng'] = json.dumps([kind, keys.tolist(), position, has_gauss, cached])
    os.replace(temporary, os.path.join(folder, 'checkpoint.weights.h5'))


def _restore_checkpoint(model, folder, batch_size, data_sizes):
    path = os.path.join(folder, 'checkpoint.weights.h5')
    with h5py.File(path, 'r') as weights:
        state = weights['training_state']
        if state.attrs['batch_size'] != batch_size or tuple(state.attrs['data_sizes']) != data_sizes:
            raise ValueError('Resume with the original batch size and both original datasets.')
        epoch = int(state.attrs['epoch'])
        poolA = list(state['poolA'][:])
        poolB = list(state['poolB'][:])
        rng = json.loads(state.attrs['numpy_rng'])
    model.load_weights(path)
    np.random.set_state(tuple(rng))
    return epoch, poolA, poolB


def train_cycleGAN(disA, disB, genA2B, genB2A, cganA2B, cganB2A, dataA, dataB, 
                   batch_size=1, epochs=10, summary_interval=10, name='cycleGAN', nameA2B='GenA2B', nameB2A='GenB2A',
                   checkpoint_interval=1, resume_from=None):
    """
    Train a CycleGAN model for image-to-image translation.

    Args:
        disA (keras.models.Model): Discriminator model for domain A.
        disB (keras.models.Model): Discriminator model for domain B.
        genA2B (keras.models.Model): Generator model from domain A to B.
        genB2A (keras.models.Model): Generator model from domain B to A.
        cganA2B (keras.models.Model): CycleGAN model for domain A to B translation.
        cganB2A (keras.models.Model): CycleGAN model for domain B to A translation.
        dataA (numpy.ndarray): Training data for domain A.
        dataB (numpy.ndarray): Training data for domain B.
        batch_size (int, optional): Batch size for training. Default is 1.
        epochs (int, optional): Number of training epochs. Default is 10.
        summary_interval (int, optional): Interval (in terms of epochs) for saving 
        output plots and models. Default is 10.
        nameA2B (str, optional): The name of the gen model A2B (default is 'GenA2B').
        Relative path supported.
        nameB2A (str, optional): The name of the gen model B2A (default is 'GenB2A'). 
        Relative path supported.

        checkpoint_interval (int): Save every this many epochs and at the final epoch.
        resume_from (str or Path): Existing run folder. Rebuild the same models
            and use the original datasets and batch size. epochs is the total target.

    Returns:
        None
    """
    
    if not isinstance(checkpoint_interval, (int, np.integer)) or checkpoint_interval < 1:
        raise ValueError('checkpoint_interval must be a positive number of epochs.')
    data_sizes = (len(dataA), len(dataB))
    if batch_size < 1 or min(data_sizes) == 0:
        raise ValueError('Use a positive batch size and provide images in both domains.')

    model = _checkpoint_model(cganA2B, cganB2A)
    completed_epochs = 0
    img_poolA, img_poolB = [], []
    if resume_from is None:
        curr_time = datetime.now().strftime('%Y%m%d%H%M')
        output_folder = f'{name}_{curr_time}'
        os.makedirs(output_folder)
    else:
        output_folder = os.fspath(resume_from)
        completed_epochs, img_poolA, img_poolB = _restore_checkpoint(
            model, output_folder, batch_size, data_sizes)
        if completed_epochs >= epochs:
            print(f'Checkpoint already contains {completed_epochs} completed epochs.')
            return

    print(f'CycleGAN run folder: {output_folder}', flush=True)
    log_fileName = os.path.join(output_folder, 'training_log.txt')
    with open(log_fileName, 'a') as log_file:
        if resume_from is not None:
            log_file.write(f'\nResuming after checkpoint epoch {completed_epochs}\n')
        log_file.write(f'batch size={batch_size}\n')
        log_file.write(f'epochs={epochs}\n')
        log_file.write(f'summary interval={summary_interval}\n')
        log_file.write(f'data size={len(dataA)}\n')
        log_file.write('\n')

        # output patch shape of the patchGAN discriminator
        patch_size = disA.output_shape[1]


        batch_per_epoch = (max(data_sizes) + batch_size - 1) // batch_size

        train_iterations = batch_per_epoch * epochs

        start_time = datetime.now()

        start_step = completed_epochs * batch_per_epoch
        for step in tqdm(range(start_step, train_iterations), initial=start_step, total=train_iterations):
            # randomly selecting a real sample from both domain
            idx_A = np.random.randint(0, len(dataA), size=batch_size)
            idx_B = np.random.randint(0, len(dataB), size=batch_size)
            X_realA = dataA[idx_A]
            X_realB = dataB[idx_B]
            # creating labels for them. lebel is 1 for real samples
            y_realA = np.ones(shape=(batch_size, patch_size, patch_size, 1))
            y_realB = np.ones(shape=(batch_size, patch_size, patch_size, 1))

            # using the batch of real samples generate fake samples with generator models
            X_fakeA, y_fakeA = mu.generate_fake_samples(genB2A, X_realB, patch_size)
            X_fakeB, y_fakeB = mu.generate_fake_samples(genA2B, X_realA, patch_size)

            # maintain the pool with the generated images
            X_fakeA = mu.update_generated_image_pool(img_poolA, X_fakeA)
            X_fakeB = mu.update_generated_image_pool(img_poolB, X_fakeB)

            # train the generator model to generate from domain A to B
            genA2B_loss, _, _, _, _ = cganA2B.train_on_batch([X_realA, X_realB], [y_realB, X_realB, X_realA, X_realB])
            # train the discriminator model for B
            disB_loss1 = disB.train_on_batch(X_realB, y_realB)
            disB_loss2 = disB.train_on_batch(X_fakeB, y_fakeB)


            # train the generator model to generate from domain B to A
            genB2A_loss, _, _, _, _ = cganB2A.train_on_batch([X_realB, X_realA], [y_realA, X_realA, X_realB, X_realA])
            # train the discriminator model for A
            disA_loss1 = disA.train_on_batch(X_realA, y_realA)
            disA_loss2 = disA.train_on_batch(X_fakeA, y_fakeA)

            # tracking the model train loss
            log_message = (f'Epoch> {int(step/batch_per_epoch) +1}/{epochs} > Ite> {step+1}/{train_iterations} '
                  f'disA[{disA_loss1:.5f}, {disA_loss2:.5f}] '
                  f'disB[{disB_loss1:.5f}, {disB_loss2:.5f}] '
                  f'gen[{genA2B_loss:.5f}, {genB2A_loss:.5f}]\n')

            log_file.write(log_message)
            print(log_message)


            #save the model and generated output after defined intervals
            if (step+1) % (batch_per_epoch*summary_interval) == 0:
                mu.evaluate_model_performance(genA2B, dataA, step+1, name=os.path.join(output_folder, nameA2B))
                mu.evaluate_model_performance(genB2A, dataB, step+1, name=os.path.join(output_folder, nameB2A))


            if (step + 1) % batch_per_epoch == 0:
                epoch = (step + 1) // batch_per_epoch
                if epoch % checkpoint_interval == 0 or epoch == epochs:
                    log_file.flush()
                    _save_checkpoint(model, output_folder, epoch, batch_size, data_sizes, img_poolA, img_poolB)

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
