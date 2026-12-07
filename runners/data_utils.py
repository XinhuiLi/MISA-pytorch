import os
import torch
import numpy as np
from picard import picard
from skimage.transform import resize
from torchvision.datasets import MNIST, SVHN

def split_sim_data(x, y, s, n_segment, n_obs_per_seg):
    ind_list_train, ind_list_valid, ind_list_test = [], [], []
    for i in range(n_segment):
        ind_list_train += np.arange(i*n_obs_per_seg*3, i*n_obs_per_seg*3+n_obs_per_seg).tolist()
        ind_list_valid += np.arange(i*n_obs_per_seg*3+n_obs_per_seg, i*n_obs_per_seg*3+2*n_obs_per_seg).tolist()
        ind_list_test += np.arange(i*n_obs_per_seg*3+2*n_obs_per_seg, (i+1)*n_obs_per_seg*3).tolist()
    x_train = x[ind_list_train,:,:]
    y_train = y[ind_list_train,:]
    s_train = s[ind_list_train,:,:]
    x_valid = x[ind_list_valid,:,:]
    y_valid = y[ind_list_valid,:]
    s_valid = s[ind_list_valid,:,:]
    x_test = x[ind_list_test,:,:]
    y_test = y[ind_list_test,:]
    s_test = s[ind_list_test,:,:]
    return x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test


def split_sim_img_data(x, y, s, n_segment, n_obs_per_seg):
    ind_list_train, ind_list_valid, ind_list_test = [], [], []
    for i in range(n_segment):
        ind_list_train += np.arange(i*n_obs_per_seg, int((i+0.6)*n_obs_per_seg)).tolist()
        ind_list_valid += np.arange(int((i+0.6)*n_obs_per_seg), int((i+0.8)*n_obs_per_seg)).tolist()
        ind_list_test += np.arange(int((i+0.8)*n_obs_per_seg), int((i+1)*n_obs_per_seg)).tolist()
    x_train = x[ind_list_train,:,:]
    y_train = y[ind_list_train,:]
    s_train = s[ind_list_train,:,:]
    x_valid = x[ind_list_valid,:,:]
    y_valid = y[ind_list_valid,:]
    s_valid = s[ind_list_valid,:,:]
    x_test = x[ind_list_test,:,:]
    y_test = y[ind_list_test,:]
    s_test = s[ind_list_test,:,:]
    return x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test


def split_img_data(data):
    x_train = data['x_train']
    x_valid = data['x_valid']
    x_test = data['x_test']
    y_train = data['y_train']
    y_valid = data['y_valid']
    y_test = data['y_test']
    return x_train, y_train, x_valid, y_valid, x_test, y_test


def split_data(x, y, labels):
    # stratified split based on labels
    # 60% for training, 20% for validation, 20% for testing
    n_labels = len(np.unique(labels))
    ind_list_train, ind_list_valid, ind_list_test = [], [], []
    for i in range(n_labels):
        ind = np.where(labels == i)[0]
        ind_train = ind[:int(len(ind)*0.6)]
        ind_valid = ind[int(len(ind)*0.6):int(len(ind)*0.8)]
        ind_test = ind[int(len(ind)*0.8):]
        ind_list_train += ind_train.tolist()
        ind_list_valid += ind_valid.tolist()
        ind_list_test += ind_test.tolist()
    x_train = x[ind_list_train,:,:]
    y_train = y[ind_list_train,:]
    x_valid = x[ind_list_valid,:,:]
    y_valid = y[ind_list_valid,:]
    x_test = x[ind_list_test,:,:]
    y_test = y[ind_list_test,:]
    return x_train, y_train, x_valid, y_valid, x_test, y_test

def load_mnist_svhn(data_path):
    # load MNIST and SVHN data
    mnist_data = MNIST(root=data_path, train=True, download=False)
    svhn_data = SVHN(root=data_path, split="train", download=False)
    svhn_data_grayscale = (
        0.3 * svhn_data.data[:, 0, :, :].astype(np.float32)
        + 0.59 * svhn_data.data[:, 1, :, :].astype(np.float32)
        + 0.11 * svhn_data.data[:, 2, :, :].astype(np.float32)
    )
    svhn_data_resized = resize(
        svhn_data_grayscale,
        (svhn_data_grayscale.shape[0], 28, 28),
        anti_aliasing=True,
    ).astype(np.float32)

    # convert SVHN to grayscale and resize to 28x28
    mnist_idx_path = os.path.join(data_path, "mnist_svhn_idx_data_mul_1/train/mnist_idx.pt")
    svhn_idx_path = os.path.join(data_path, "mnist_svhn_idx_data_mul_1/train/svhn_idx.pt")
    mnist_idx = torch.load(mnist_idx_path, weights_only=True)
    svhn_idx = torch.load(svhn_idx_path, weights_only=True)
    if isinstance(mnist_idx, torch.Tensor):
        mnist_idx = mnist_idx.numpy()
    if isinstance(svhn_idx, torch.Tensor):
        svhn_idx = svhn_idx.numpy()

    order = np.arange(len(mnist_idx))
    np.random.seed(7)
    np.random.shuffle(order)

    labels = mnist_data.targets.numpy()[mnist_idx][order]
    mnist = mnist_data.data.numpy()[mnist_idx][order].astype(np.float32) / 255.0
    svhn = svhn_data_resized[svhn_idx][order] / 255.0

    # flatten image dimension 28x28 to 784
    mnist_flat = mnist.reshape(mnist.shape[0], -1)
    svhn_flat = svhn.reshape(svhn.shape[0], -1)

    # concatenate the two modalities along a third dimension
    x = np.stack((mnist_flat, svhn_flat), axis=2)
    # one hot encode the labels
    y = np.eye(10, dtype=np.float32)[labels]

    x_train, y_train, x_valid, y_valid, x_test, y_test = split_data(x, y, labels)

    return x_train, y_train, x_valid, y_valid, x_test, y_test


def rgb2gray(img):
    return 0.3 * img[:, 0, :, :] + 0.59 * img[:, 1, :, :] + 0.11 * img[:, 2, :, :]


def load_polymnist(data_path):
    split = "train"

    data_list = []
    # load M2 and M4 as grayscale images
    for m in [1, 3]:
        datapath = os.path.join(data_path, "MMNIST", split, f"m{m}.pt")
        data = torch.load(datapath, weights_only=True).numpy()
        data_gray = rgb2gray(data)
        data_gray_flat = data_gray.reshape(data_gray.shape[0], -1)
        data_list.append(data_gray_flat)
    x = np.stack(data_list, axis=2)

    label_path = os.path.join(data_path, "MMNIST", split, "labels.pt")
    labels = torch.load(label_path, weights_only=True).numpy()
    y = np.eye(10, dtype=np.float32)[labels]

    x_train, y_train, x_valid, y_valid, x_test, y_test = split_data(x, y, labels)
    return x_train, y_train, x_valid, y_valid, x_test, y_test


def run_picard(x):
    _, _, x_ica = picard(x.T,
                         ortho=False,
                         extended=False,
                         centering=False,
                         whiten=True)
    scale = np.linalg.norm(x_ica, axis=1)
    x_ica_norm = x_ica / scale[:, None]
    return x_ica_norm.T