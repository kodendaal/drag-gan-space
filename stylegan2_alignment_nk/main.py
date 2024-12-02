import pickle
import numpy as np
import torch
from PIL import Image

from generate import generate_images_from_network
from projector import run_projection


# def load_model(model_path, device):
#     with open(model_path, 'rb') as f:
#         G = pickle.load(f)['G_ema'].device()
#
#     return G

if __name__ == "__main__":

    dog_model_path = './pretrained_models/afhqdog.pkl'
    cat_model_path = './pretrained_models/afhqcat.pkl'

    seeds = list(range(1,11))
    truncation_psi = 0.7
    outdir = './output_images'

    # Call the function
    generate_images_from_network(
        network_pkl=dog_model_path,
        seeds=seeds,
        truncation_psi=truncation_psi,
        outdir=outdir
    )

    #
    # @click.command()
    # @click.option('--network', 'network_pkl', help='Network pickle filename', required=True)
    # @click.option('--target', 'target_fname', help='Target image file to project to', required=True, metavar='FILE')
    # @click.option('--num-steps', help='Number of optimization steps', type=int, default=1000, show_default=True)
    # @click.option('--seed', help='Random seed', type=int, default=303, show_default=True)
    # @click.option('--save-video', help='Save an mp4 video of optimization progress', type=bool, default=True,
    #               show_default=True)
    # @click.option('--outdir', help='Where to save the output images', required=True, metavar='DIR')
    # def run_projection(
    #         network_pkl: str,
    #         target_fname: str,
    #         outdir: str,
    #         save_video: bool,
    #         seed: int,
    #         num_steps: int
    # ):
    #
    #
    # G_dog = (dog_model_path, device)
    # G_cat = (cat_model_path, device)