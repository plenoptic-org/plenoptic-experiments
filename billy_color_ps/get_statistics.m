function get_matlab_statistics(img, Nsc, Nor, Na, output_path)

    params = textureColorAnalysis(img, Nsc, Nor, Na);

    [Ny,Nx,Nclr] = size(img);
    imPCA = reshape(double(img),Ny*Nx,Nclr);
    pca_mean = mean(imPCA).';
    imPCA = imPCA - ones(Ny*Nx,Nclr)*diag(pca_mean);
    Cclr0 = innerProd(imPCA)/(Ny*Nx);
    [V,D] = eig(Cclr0);
    pcaMatrix = V*pinv(sqrt(D));
    imPCA = imPCA*pcaMatrix;
    imPCA = reshape(imPCA,Ny,Nx,Nclr);

    save(output_path, "params", "pcaMatrix", "imPCA", "-v7");
end

img_dir = "inputs/";
addpath(genpath("/mnt/home/wbroderick/textureSynth"))
addpath(genpath("/mnt/home/wbroderick/matlabPyrTools"))
addpath(genpath("/mnt/home/wbroderick/colorTextureSynth"))

for im = ["DSCF4315", "d30_2089", "d30_2180", "d30_2189"]
    for Nsc = [1, 2, 4]
        img = imread(fullfile(img_dir, im + ".png"));
        output_path = "matlab_" + im + "_Nsc-" + Nsc + "_Nor-4_Na-7.mat";
        get_matlab_statistics(img, Nsc, 4, 7, fullfile("matlab_statistics", output_path));
    end
end
