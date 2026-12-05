# \# 🛡️ DeepGuard – AI-Based Deepfake Detection System

# 

# DeepGuard is an AI-powered deepfake image detection system designed to classify facial images as \*\*Real or Fake\*\* using deep learning.

# 

# The project uses EfficientNet-B0 with transfer learning and provides an interactive web interface built with Streamlit.

# 

# \## 🚀 Features

# 

# \- Real and fake facial image classification.

# \- EfficientNet-B0 deep learning architecture.

# \- Face detection and cropping using OpenCV.

# \- Image upload and prediction through a Streamlit interface.

# \- Real and fake prediction scores.

# \- GPU acceleration using CUDA when available.

# \- Model evaluation using accuracy, precision, recall and F1-score.

# 

# \## 🧠 Technologies Used

# 

# | Technology | Purpose |

# |---|---|

# | Python | Programming language |

# | PyTorch | Deep learning framework |

# | EfficientNet-B0 | Image classification model |

# | OpenCV | Face detection and image processing |

# | Streamlit | Frontend web application |

# | Scikit-learn | Model evaluation |

# | FaceForensics++ | Deepfake dataset |

# 

# \## 🏗️ Project Structure

# 

# ```text

# DeepGuard/

# │

# ├── app.py

# ├── src/

# │   ├── train.py

# │   ├── evaluate.py

# │   ├── dataset.py

# │   ├── extract\_video\_frames.py

# │   └── threshold\_analysis.py

# │

# ├── models/

# │   └── faceforensics\_best\_model.pth

# │

# ├── dataset/

# │

# ├── notebooks/

# │

# ├── .gitignore

# └── README.md

# ```

# 

# \## ⚙️ Installation

# 

# 1\. Clone the repository:

# 

# ```bash

# git clone https://github.com/YOUR\_USERNAME/DeepGuard.git

# ```

# 

# 2\. Navigate to the project:

# 

# ```bash

# cd DeepGuard

# ```

# 

# 3\. Create a virtual environment:

# 

# ```bash

# python -m venv venv

# ```

# 

# 4\. Activate the environment on Windows:

# 

# ```bash

# venv\\Scripts\\activate

# ```

# 

# 5\. Install dependencies:

# 

# ```bash

# python -m pip install torch torchvision streamlit opencv-python pillow numpy scikit-learn pandas

# ```

# 

# \## ▶️ Run the Application

# 

# Make sure the trained model checkpoint is available at:

# 

# ```text

# models/faceforensics\_best\_model.pth

# ```

# 

# Start the application:

# 

# ```bash

# streamlit run app.py

# ```

# 

# Open the local URL displayed in your terminal.

# 

# \## 📊 Model Evaluation

# 

# The FaceForensics++ subset experiment produced the following preliminary results:

# 

# | Metric | Result |

# |---|---:|

# | Test Accuracy | 90.75% |

# | Fake Precision | 92.49% |

# | Fake Recall | 96.25% |

# | Fake F1-Score | 94.33% |

# 

# \*\*Note:\*\* These results come from a limited dataset subset with an imbalanced test set. They should not be interpreted as evidence of general performance on unseen deepfakes.

# 

# \## 📂 Dataset

# 

# This project uses a subset of FaceForensics++ for model training and evaluation.

# 

# The dataset is not included in this repository. Users must obtain access and follow the dataset's official terms of use.

# 

# \## 🔮 Future Improvements

# 

# \- Video-based deepfake detection.

# \- Improved face detection and preprocessing.

# \- Grad-CAM visualization.

# \- Model performance improvements.

# \- Detection history and downloadable reports.

# \- Deployment using cloud platforms.

# 

# \## 👨‍💻 Author

# 

# \*\*Sajjad R P\*\*

# 

# GitHub: https://github.com/sajjadrp17

# 

# LinkedIn: https://www.linkedin.com/in/sajjad-rp/

