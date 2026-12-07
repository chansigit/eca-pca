# bash snap.sh WORKTREE NAME: copy the built package (eca_pca/ with its .so) to snap/NAME, stamped with the commit
set -euo pipefail
W=$1; D=/scratch/users/chensj16/eca-pca-dev/round4/snap/$2
rm -rf $D; mkdir -p $D; cp -r $W/eca_pca $D/; rm -rf $D/eca_pca/__pycache__
(git -C $W log --oneline -1; git -C $W diff --stat) > $D/COMMIT; sha256sum $D/eca_pca/*.so > $D/SHA
cat $D/COMMIT
