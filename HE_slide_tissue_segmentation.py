import os, sys
import argparse

import numpy as np
import random
import openslide
import PIL
from PIL import Image
import cv2

from tqdm import tqdm

from skimage import img_as_ubyte

os.environ["SM_FRAMEWORK"] = "tf.keras"
from tensorflow import keras
import segmentation_models as sm


current_dir = os.getcwd()

parser = argparse.ArgumentParser(description='H&E Tissue Segmentation')
parser.add_argument('--data_dir', type=str, default="", help="path to the data directory.")
parser.add_argument('--output_dir', type=str, default=current_dir, help="path to the output directory.")
parser.add_argument('--seg_method', type=str, default='OTSU', choices=['OTSU', 'UNET'])
parser.add_argument('--UNET_weights', type=str, default="./UNET_Weights/unet_mobilenet_50ep_Final_Dataset_Augment_Npp_Loss_snsp.h5", help="path to the weights of unet segmentation model.")
parser.add_argument('--color_norm', type=str, default='False', choices=['True', 'False'])
parser.add_argument('--thumbnail_size', type=int, default=1024)
parser.add_argument('--seed', type=int, default=8, help="Random seed for reproducible experiment (default: 8).")


args = parser.parse_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


Seg_model = sm.Unet('mobilenet')
Seg_model.load_weights(args.UNET_weights)

def auto_adjust_image(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Adjusts contrast and brightness of a numpy array image using CLAHE.
    
    Args:
        image (numpy.ndarray): Input image (BGR or Grayscale).
        clip_limit (float): Threshold for contrast limiting.
        tile_grid_size (tuple): Size of grid for histogram equalization.
        
    Returns:
        adjusted_image (numpy.ndarray): The enhanced image.
    """
    # Check if image is color (3 channels) or grayscale
    if len(image.shape) == 3:
        # Convert to LAB color space
        # L = Lightness, A/B = color dimensions
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)

        # Apply CLAHE to the L-channel only
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        cl = clahe.apply(l_channel)

        # Merge back and convert to BGR
        limg = cv2.merge((cl, a, b))
        adjusted_image = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    else:
        # For grayscale images, apply CLAHE directly
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        adjusted_image = clahe.apply(image)

    return adjusted_image



def unet_tissue_segmentation(Slide, thumb_size=1024, Color_Normalize=False):
    
    patch_read_size = 256
    in_patch_pad = (1024 - patch_read_size)//2
    
    Img = Slide.get_thumbnail((thumb_size, thumb_size)) ## when you read thumbnail
    Img = np.asarray(Img.convert("RGB"))

    Img_thumb = Img

    if Color_Normalize:
        Img = auto_adjust_image(Img)
    
    h = Img.shape[0]
    w = Img.shape[1]
    bottom_padding_size = (patch_read_size-(h%patch_read_size))%patch_read_size
    right_padding_size = (patch_read_size-(w%patch_read_size))%patch_read_size
    padded_img = cv2.copyMakeBorder(
        Img,
        top=0,
        bottom=bottom_padding_size,
        left=0,
        right=right_padding_size,
        borderType=cv2.BORDER_CONSTANT,
        value=[255, 255, 255]
    )
    
    # This part goes through the patches of the thumbnail and segments each patch. 
    mask_patch_list = []
    for j in range(0, padded_img.shape[0], patch_read_size):
        row_mask_patch_list = []

        for i in range(0, padded_img.shape[1], patch_read_size):
            # This part adds padding to each patch to make its size to 1024, which is the network input size.
            # Experiments show that the network yields better results if some padding is added and the parts 
            # at the patch borders are not needed to be segmented
            cur_patch = padded_img[max(0, j-in_patch_pad):min((j+patch_read_size+in_patch_pad), padded_img.shape[0]), 
                                    max(0, i-in_patch_pad):min((i+patch_read_size+in_patch_pad), padded_img.shape[1])]
                            
            top_border = (1024-cur_patch.shape[0])//2
            bottom_bordder = 1024 - (top_border + cur_patch.shape[0])
            left_border = (1024-cur_patch.shape[1])//2
            right_border = 1024 - (left_border + cur_patch.shape[1])
            
            cur_patch = cv2.copyMakeBorder(
                cur_patch,
                top=top_border,
                bottom=bottom_bordder,
                left=left_border,
                right=right_border,
                borderType=cv2.BORDER_CONSTANT,
                value=[255, 255, 255]
            )
                
            # Segmenting the patches using the network
            network_inp = np.array([cur_patch/255])
            cur_patch_mask = Seg_model.predict(network_inp)
                
                
            res_patch_st_j = top_border+min(j, in_patch_pad)
            res_patch_st_i = left_border+min(i, in_patch_pad)
            cur_patch_mask = cur_patch_mask[:, res_patch_st_j:res_patch_st_j + patch_read_size, 
                                                   res_patch_st_i:res_patch_st_i + patch_read_size, :]

                
            cur_patch_mask = cur_patch_mask.reshape((patch_read_size, patch_read_size, 1))

            row_mask_patch_list.append(cur_patch_mask) # adding the patch to a list to concat them later

        mask_patch_list.append(row_mask_patch_list)

    # This part concat the patches together, binarizes it and saves the segmented mask
    padded_thmb_mask = cv2.vconcat([cv2.hconcat(im_list_h) for im_list_h in mask_patch_list])
    padded_thmb_mask = (padded_thmb_mask*255).astype('uint8')
    ret2, padded_thmb_mask_binary = cv2.threshold(padded_thmb_mask,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    padded_thmb_mask_binary = padded_thmb_mask_binary[0:h, 0:w]

    return_val, seg_mask = cv2.threshold(padded_thmb_mask_binary, 0 , 255, cv2.THRESH_BINARY)
    
    return Img_thumb, seg_mask


### Otsu Segmentation on thumbnail
def Otsu_Seg(Slide, thumb_size=1024, Color_Normalize=False):
    
    Img = Slide.get_thumbnail((thumb_size, thumb_size)) ## when you read thumbnail
    Img_thumb = np.asarray(Img.convert("RGB"))

    if Color_Normalize:
        Img = auto_adjust_image(Img_thumb)
    
    gray_Img = cv2.cvtColor(Img, cv2.COLOR_RGB2GRAY)
    gray_Img = cv2.GaussianBlur(gray_Img, (5,5), 0)
    ret, seg = cv2.threshold(gray_Img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    seg_mask = (255 - seg)
    
    return Img_thumb, seg_mask


if __name__ == '__main__':
    print("H&E Tissue Segmentation")
    set_seed(args.seed) # Set seed for reproducibility

    extensions = ["svs"]
    slide_List = [fn for fn in os.listdir(args.data_dir) if any(fn.endswith(ext) for ext in extensions)]

    thumbnail_dir = os.path.join(args.output_dir, "thumbnails")
    os.makedirs(thumbnail_dir, exist_ok=True)

    mask_dir = os.path.join(args.output_dir, f"tissue_mask_{args.seg_method}")
    os.makedirs(mask_dir, exist_ok=True)

    for S in tqdm(slide_List):

        slide_dir = os.path.join(args.data_dir, S)
        slide = openslide.OpenSlide(slide_dir)

        mask_save_dir = os.path.join(mask_dir, f"{S[:-4]}_mask.png")
        thumb_save_dir = os.path.join(mask_dir, f"{S[:-4]}_thumb.jpg")

        if os.path.exists(mask_save_dir):
            print(f"{S} mask already generated.")
        else:

            if args.seg_method == "OTSU":
                if args.color_norm == True:
                    Img_thumb, seg_mask = Otsu_Seg(Slide=slide, thumb_size=args.thumbnail_size, Color_Normalize=True)
                else:
                    Img_thumb, seg_mask = Otsu_Seg(Slide=slide, thumb_size=args.thumbnail_size, Color_Normalize=False)

            elif args.seg_method == "UNET":
                if args.color_norm == True:
                    Img_thumb, seg_mask = unet_tissue_segmentation(Slide=slide, thumb_size=args.thumbnail_size, Color_Normalize=True)
                else:
                    Img_thumb, seg_mask = unet_tissue_segmentation(Slide=slide, thumb_size=args.thumbnail_size, Color_Normalize=False)


            seg_mask = Image.fromarray(seg_mask)
            seg_mask.save(mask_save_dir)
            Img_thumb = Image.fromarray(Img_thumb)
            Img_thumb.save(thumb_save_dir)

