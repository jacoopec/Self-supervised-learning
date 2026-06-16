in DINO the Teacher and thestudnt ar fed with multi-crops at different resolution (local and global views)
Since they represent the same object, their ebeddings should be similar. 


 how to avoid collapsed solutions?
DINO incorporates sharpening and
centering operations to avoid assigning all
samples to the same class. The center c is
updated with an exponential moving
average:
