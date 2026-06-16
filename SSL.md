Ci sono diversi approcci al  SSL:
-pretext task.Si focalizzano sul "visual common sense"  predirre rotazioni, inpainting, colorazione e riarrangiamnti.
I modelli sono forzati ad imparare buone features di immagini naturali. 
Non contano le performance ma quanto le features imparate siano utili per i task di downstream (classificazione, detection, segmvntation).
Ma le rappresntazioni imparate potrebbero non essere generali e legat ad un particolare pretext task.

-contrastive learning
e' un pretext task più generico, che si basa sull'avvicinare nello spazio delle rappresentazioni elementi simili ed allontanare elementi  diversi tra di loro.



## Autoregressive generation

The autoregressive model predicts future behavior based on past behavior. Any data that
comes with an innate sequential order can be modeled with regression.

## Contrastive Representation learning
The goal of Contrastive Representation Learning is to learn such an embedding
space in which similar sample pairs stay close to each other while dissimilar ones are far apart.

