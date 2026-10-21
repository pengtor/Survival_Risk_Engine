{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = [
    (pkgs.python3.withPackages (ps: with ps; [
      # data
      pandas
      numpy

      # charts
      matplotlib

      # survival models
      lifelines
      scikit-survival
      scikit-learn

      # deep learning
      torch

      # API
      fastapi
      uvicorn
      httpx
    ]))

    # command-line tools for downloading data
    pkgs.curl
    pkgs.unzip
  ];
}
