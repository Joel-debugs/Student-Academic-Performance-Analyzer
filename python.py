import matplotlib.pyplot as plt
from PIL import Image

# Load an image
img = Image.open("sample.jpg")

# Display image
plt.imshow(img)
plt.title("Displaying an Image")
plt.axis("off")
plt.show()