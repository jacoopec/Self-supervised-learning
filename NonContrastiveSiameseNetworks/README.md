these are based on the concept to  learn similarity representation for  different augmented views of the same sample, but no contrastive  component for thenegative sample. 
the training procedure may result in a collapsed solution, (same representation for distant inputs)

when negatives are missing, positives are forced to stay close, which push the represntation more close to each other.

they learn this similarity representations without negatives by leveraging momentum encoders (exponenential moving average encoders) 

Several SSL frameworks exploit a teacher-student paradigm where the teacher encoder is
updated from the student model with exponential moving average (EMA).





