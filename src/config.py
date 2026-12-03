VARIANT = 4
SEED = VARIANT
SR = 16000                     
LANG = "uk"
STUDENT_ID = "s01"             
TEST_SPEAKERS = ["s02", "s05"]  
ASR_MODELS = ["openai/whisper-base", "openai/whisper-large-v3-turbo",
              "Yehor/w2v-bert-uk"]  
FT_MODEL = "openai/whisper-base"   
FT_DIR = "models/whisper-ft"        
FREEZE_ENCODER = True              
LR, EPOCHS, BATCH = 3e-5, 8, 8
MIN_P = 0.30                        # поріг впевненості класифікатора інтентів
