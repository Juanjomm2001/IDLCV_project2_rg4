#!/bin/bash
bsub -app c02516_1g.10gb < bsub_train_per_frame.sh
bsub -app c02516_1g.10gb < bsub_train_c3d.sh
bsub -app c02516_1g.10gb < bsub_train_earlyfusion.sh
bsub -app c02516_1g.10gb < bsub_train_latefusion.sh