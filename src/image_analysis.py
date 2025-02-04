from PIL import Image
from PIL import ImageDraw
from PIL import ImageGrab
import helpers
import numpy as np
import cv2
import asyncio

##########################################################################################
# Calculates the color histogram difference between two PIL images.
# Returns a value representing the histogram difference
##########################################################################################
def color_histogram_difference(image1, image2, color_space='RGB', method='euclidean'):
        # Ensure both images are in the same colorspace
    if color_space.upper() == 'RGB':
        img1_rgb = image1.convert('RGB')
        img2_rgb = image2.convert('RGB')
        channels = ['R', 'G', 'B']
    elif color_space.upper() == 'HSV':
        img1_rgb = image1.convert('HSV')
        img2_rgb = image2.convert('HSV')
        channels = ['H', 'S', 'V']
    else:
        raise ValueError(f"Invalid color_space: {color_space}. Choose 'RGB' or 'HSV'.")

    hist1 = img1_rgb.histogram(mask=None)
    hist2 = img2_rgb.histogram(mask=None)

        # Normalize values
    hist1_norm = np.array(hist1) / sum(hist1) if sum(hist1) > 0 else np.array(hist1)
    hist2_norm = np.array(hist2) / sum(hist2) if sum(hist2) > 0 else np.array(hist2)

    if method.lower() == 'euclidean':
        return np.sqrt(np.sum((hist1_norm - hist2_norm)**2))
    else:
        raise ValueError(f"Invalid method: {method}. Choose 'euclidean'.")

##########################################################################################
# Detects changes in edge features. Returns the absolute difference in number of edge pixels.
# Returns None if there's an issue
# https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
##########################################################################################
def edge_feature_change(image1, image2, canny_threshold1=100, canny_threshold2=200):
    try:
            # Convert PIL images to grayscale OpenCV images (NumPy arrays)
        image1_gray_np = np.array(image1.convert('L'))
        image2_gray_np = np.array(image2.convert('L'))

            # Apply Canny edge detection
        edges1 = cv2.Canny(image1_gray_np, canny_threshold1, canny_threshold2)
        edges2 = cv2.Canny(image2_gray_np, canny_threshold1, canny_threshold2)

            # Calculate edge feature: Number of edge pixels (non-zero pixels in edge map)
        edge_pixels1 = np.count_nonzero(edges1)
        edge_pixels2 = np.count_nonzero(edges2)

        # Calculate the change in edge feature (absolute difference)
        edge_change_value = abs(edge_pixels1 - edge_pixels2)

        return edge_change_value

    except Exception as e:
        print(f"Error in edge_feature_change: {e}")
        return None

##########################################################################################
# Testing
##########################################################################################
async def test_color_histogram_difference():
    image1 = ImageGrab.grab()
    await asyncio.sleep(0.25)
    image2 = ImageGrab.grab()

    color_difference = color_histogram_difference(image1, image2)
    print("Color change:", color_difference)

async def test_edge_feature_change():
    image1 = ImageGrab.grab()
    await asyncio.sleep(0.25)
    image2 = ImageGrab.grab()

    edge_change = edge_feature_change(image1, image2)
    print("Edge change:", edge_change)

async def main():
    async with asyncio.TaskGroup() as tg:
        tg.create_task(helpers.run_periodically(test_edge_feature_change, 0.5))
        tg.create_task(helpers.run_periodically(test_color_histogram_difference, 0.5))

if __name__ == "__main__":
    asyncio.run(main())
