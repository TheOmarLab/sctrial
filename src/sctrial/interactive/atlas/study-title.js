// The proposed study title is the file name without its extension, the suffix
// that the atlas adds to an exported file, and underscore separators.
export function defaultStudyTitle(fileName) {
  const title = String(fileName ?? '')
    .replace(/\.(?:h5ad|hdf5|h5)$/i, '')
    .replace(/_with_gsea$/i, '')
    .replace(/_+/g, ' ')
    .trim();
  return title || 'Uploaded H5AD';
}
