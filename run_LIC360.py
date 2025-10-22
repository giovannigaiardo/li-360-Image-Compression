import os
import glob
import subprocess

glob_filenames = glob.glob('./ctc360_512x1024_gray/*.png') # All

params_array = [ 1, 2, 3, 4, 5, 6, 7, 8]

# Organiza filenames em ordem alfabetica
glob_filenames.sort()
print("Total de imagens:", str(len(glob_filenames)))
print(glob_filenames)

for i_imagem in range(0,len(glob_filenames)): 
    for param in params_array:
        #print(param)
        # Executa o encoding
        print("Iniciando encoding...")
        #subprocess.run(['python3', './test/lic360_demo.py','--enc',], check=True)#+str(glob_filenames[i_imagem])+' --code-list code_a --model-idx '+str(param)+''], check=True)
        os.system('python3 ./test/lic360_demo.py --enc --img-list '+str(glob_filenames[i_imagem])+' --code-list code_a --model-idx '+str(param)+' --ssim' )
        print("Encoding finalizado!")

        # Executa o decoding
        print("Iniciando decoding...")
        os.system('python3 ./test/lic360_demo.py --dec --out-list image_out_'+str(i_imagem)+'_'+str(param)+'.png --code-list code_a --model-idx '+str(param)+' --ssim' )
        print("Decoding finalizado!")

        # Executa o teste
        print("Iniciando teste...")
        os.system('python3 ./test/lic360_demo.py --test --img-list '+str(glob_filenames[i_imagem])+' --code-list code_a --model-idx '+str(param)+' --ssim' )
        print("Teste finalizado!")

        