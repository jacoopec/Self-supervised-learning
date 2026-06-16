Colorization (Zhang et al. 2016)
Colorful Image Colorization by Zhang, Isola, and Efros (2016) proposes a CNN that automatically converts grayscale images into plausible color images. The key idea is that colorization is ambiguous: the same object may have many valid colors. Instead of treating it as simple regression, the authors formulate it as a classification problem over quantized color bins in the Lab color space.

They train the model on over one million images and use class rebalancing so the network does not always predict common, dull colors. This helps produce more vivid results compared with older methods, which often generated desaturated images.

The system works in one forward pass of a CNN: input is the grayscale L channel, and the network predicts the missing a/b color channels. At test time, the predicted color distribution is converted into a final color image.

A notable contribution is that colorization is also used as a self-supervised learning task: by forcing a network to predict color from grayscale structure, it learns useful visual features. The paper shows that these learned features transfer well to other vision tasks.

In short: the paper showed that image colorization can be solved effectively with deep learning, and that predicting color is a useful pretext task for learning image representations without manual labels.