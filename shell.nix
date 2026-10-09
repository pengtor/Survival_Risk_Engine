{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = [
    (pkgs.python3.withPackages (ps: with ps; [
      pandas
      matplotlib
      lifelines
      scikit-survival
      torch
    ]))
  ];
}
