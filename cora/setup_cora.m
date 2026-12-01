function setup_cora()
% setup_cora - make sure CORA is on the MATLAB path.
%    If the environment variable CORA_DIR is set (e.g. setenv('CORA_DIR',
%    '/path/to/CORA') or `export CORA_DIR=...` before starting MATLAB), that
%    CORA checkout is added to the path. Otherwise CORA must already be on it.

d = getenv('CORA_DIR');
if ~isempty(d)
    if ~isfolder(d), error('CORA_DIR=%s is not a folder', d); end
    if ~startsWith(which('nonlinearSys'), d)
        addpath(genpath(d));
    end
end
if isempty(which('nonlinearSys'))
    error(['CORA not found. Add it to the MATLAB path or set CORA_DIR ' ...
           '(https://github.com/TUMcps/CORA).']);
end
end
