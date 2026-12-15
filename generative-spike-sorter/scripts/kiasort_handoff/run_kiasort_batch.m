function run_kiasort_batch(diagnostic)
% From the kit directory, with KIASORT/ and voltage/ beside this file.
% No arguments = strict defaults. true = NON-QUALIFYING short-input check.
if nargin == 0, diagnostic = false; end
pin = '5df7aa089a72d5d83049d316ee6ddaca516893e9';
repo = fullfile(pwd,'KIASORT');
[rc,rev] = system('git -C KIASORT rev-parse HEAD');
assert(rc == 0 && strcmp(strtrim(rev),pin),'Wrong KIASORT revision');
[rc,dirty] = system('git -C KIASORT status --porcelain');
assert(rc == 0 && isempty(dirty),'Use a clean checkout');
addpath(repo,'-begin');
assert(strcmp(which('run_kiasort_nogui'),fullfile(repo,'run_kiasort_nogui.m')));
for name = {'NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'}
    setenv(name{1},'1');
end
umap = py.importlib.import_module('umap');
np = py.importlib.import_module('numpy');
pyver = char(py.sys.version);
umapver = char(py.getattr(umap,'__version__'));
rows = jsondecode(fileread(fullfile('voltage','batch.json')));
profile = 'defaults';
if diagnostic, profile = 'diagnostic_30_chunks'; end
folder = fullfile(pwd,profile);
assert(~isfolder(folder),'Use a fresh output directory for each replay');
mkdir(folder);
batch = cell(numel(rows),1);
for i = 1:numel(rows)
    a = rows(i);
    assert(~isempty(regexp(a.key,'^[A-Za-z0-9_-]+$','once')));
    base = fullfile(pwd,'voltage',a.key);
    bin = [base '.bin'];
    assert(strcmp(filehash(bin),a.source_sha256) && strcmp(filehash([base '.xyz']),a.xyz_sha256));
    assert(dir(bin).bytes == 2*a.channels*30*a.sample_rate_hz);
    fid = fopen([base '.xyz'],'rb','ieee-le');
    channel_locations = fread(fid,[3 Inf],'double')';
    fclose(fid);
    assert(isequal(size(channel_locations),[a.channels 3]));
    channel_mapping = (1:a.channels)';
    channel_inclusion = true(a.channels,1);
    out = fullfile(folder,a.key);
    mkdir(out);
    map = fullfile(out,'channel_map.mat');
    save(map,'channel_mapping','channel_inclusion','channel_locations');
    cfg = struct('numChannels',a.channels,'samplingFrequency',a.sample_rate_hz, ...
        'dataType','int16','useGPU',false,'parallelProcessing',false,'umapSeed',0);
    if diagnostic, cfg.numSampleChunks = 30; end
    rng(0,'twister');
    np.random.seed(int32(0));
    timer = tic;
    run_kiasort_nogui(bin,out,map,cfg);
    seconds = toc(timer);
    res = fullfile(out,'RES_Sorted');
    idx = double(h5read(fullfile(res,'spike_idx.h5'),'/spike_idx'));
    labels = double(h5read(fullfile(res,'unifiedLabels.h5'),'/unifiedLabels'));
    % kiaSort_main_sortData stores one-based local index + start_sample - 1.
    idx = idx(:)-1;
    labels = labels(:);
    assert(numel(idx)==numel(labels) && all(isfinite(labels) & labels==fix(labels)));
    assert(all(idx==fix(idx) & idx>=0 & idx<30*a.sample_rate_hz));
    trains = struct();
    for id = unique(labels(labels>=0))'
        % A cell array keeps even a single spike a JSON array.
        samples = sort(idx(labels==id));
        assert(all(diff(samples)>0),'Duplicate sample within unit; report without editing');
        trains.(sprintf('u%d',id)) = num2cell(uint32(samples'));
    end
    batch{i} = struct('key',a.key,'source_sha256',a.source_sha256,'xyz_sha256',a.xyz_sha256, ...
        'kiasort_commit',pin,'kiasort_git_sha',pin,'matlab_version',version, ...
        'python_version',pyver,'umap_version',umapver,'sample_rate_hz',a.sample_rate_hz, ...
        'wall_seconds',seconds,'profile',profile,'overrides',cfg,'reference_access',false, ...
        'trains',trains);
end
fid = fopen(fullfile(folder,'handoff.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s\n',jsonencode(batch));
assert(fclose(fid)==0);
end

function value = filehash(path)
fid = fopen(path,'rb');
assert(fid>=0);
md = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    bytes = fread(fid,1048576,'*int8');
    if ~isempty(bytes), md.update(bytes); end
end
fclose(fid);
value = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2)',1,[]));
end
