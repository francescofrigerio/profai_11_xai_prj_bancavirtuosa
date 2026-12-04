
# controllo 1 data dei commit
# git log --date=iso --format="%h %ad %s" -n 20
# controllo 2 file pesanti nella cronologia
git rev-list --objects --all \
   | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
   | awk '$1=="blob" {print $3, $4}' \
   | sort -nr \
   | head -n 15

