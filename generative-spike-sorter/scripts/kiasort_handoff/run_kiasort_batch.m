function run_kiasort_batch(replay)
% ADR-33 opened panel only. Start a fresh MATLAB process for each replay.
assert(~isMATLABReleaseOlderThan('R2024b'),'MATLAB R2024b or newer required');
assert(ismember(string(replay),["replay1","replay2"]),'Specify replay1 or replay2');
pin = '5df7aa089a72d5d83049d316ee6ddaca516893e9';
repo = fullfile(pwd,'KIASORT');
[rc,rev] = system('git -C KIASORT rev-parse HEAD');
assert(rc == 0 && strcmp(strtrim(rev),pin),'Wrong KIASORT revision');
[rc,dirty] = system('git -C KIASORT status --porcelain');
assert(rc == 0 && isempty(dirty),'Use a clean checkout');
addpath(repo,'-begin');
assert(strcmp(which('run_kiasort_nogui'),fullfile(repo,'run_kiasort_nogui.m')));
assert(strcmp(which('kiaSort_main_sortData'),fullfile(repo,'kiaSort_main_sortData.m')));
assert(strcmp(which('saveh5SpikeData'),fullfile(pwd,'saveh5SpikeData.m')));
for name = {'NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'}
    setenv(name{1},'1');
end
umap = py.importlib.import_module('umap');
np = py.importlib.import_module('numpy');
pyver = char(py.sys.version);
umapver = char(py.getattr(umap,'__version__'));
insert(py.sys.path,int32(0),pwd);
exporter = py.importlib.import_module('export_kiasort');
assert(strcmp(char(py.getattr(exporter,'__file__')),fullfile(pwd,'export_kiasort.py')));
manifest = fullfile('voltage','batch.json');
assert(strcmp(filehash(manifest),'2f4e4323540014089875a4d3f2d37d48e4de4b7081b4152823f709cc59854f5d'), ...
    'Expected the registered opened 16 batch from fetch_voltage_only.py');
rows = jsondecode(fileread(manifest));
folder = fullfile(pwd,char(replay));
assert(~isfolder(folder),'Use a fresh output directory for each replay');
package = fullfile(folder,'+adr33');
mkdir(package);
original = fullfile(repo,'saveh5SpikeData.m');
writerFile = fullfile(package,'saveh5SpikeData.m');
copyfile(original,writerFile);
addpath(folder,'-begin');
assert(strcmp(which('adr33.saveh5SpikeData'),writerFile) && strcmp(filehash(writerFile),filehash(original)));
replayId = char(java.util.UUID.randomUUID());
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
        'dataType','int16','useGPU',false,'parallelProcessing',false,'umapSeed',0, ...
        'numSampleChunks',30);
    rng(0,'twister');
    np.random.seed(int32(0));
    timer = tic;
    run_kiasort_nogui(bin,out,map,cfg);
    seconds = toc(timer);
    % A writer return alone is not a completed sort. Never catch a run failure.
    writer = load(fullfile(out,'writer.mat'),'spike_idx','unifiedLabels');
    writer.completed = true;
    % Encode integer tokens, not doubles such as 1e+06. Keep KIASORT inputs unchanged.
    writer.spike_idx = int64(writer.spike_idx);
    writer.unifiedLabels = int64(writer.unifiedLabels);
    cfg.numChannels = int64(cfg.numChannels);
    cfg.samplingFrequency = int64(cfg.samplingFrequency);
    cfg.umapSeed = int64(cfg.umapSeed);
    cfg.numSampleChunks = int64(cfg.numSampleChunks);
    receipt = struct('key',a.key,'source_sha256',a.source_sha256,'xyz_sha256',a.xyz_sha256, ...
        'kiasort_commit',pin,'kiasort_git_sha',pin,'matlab_version',version, ...
        'python_version',pyver,'umap_version',umapver,'sample_rate_hz',cfg.samplingFrequency, ...
        'wall_seconds',seconds,'profile','adr33_30_chunks','overrides',cfg,'reference_access',false, ...
        'replay_id',replayId,'writer',writer);
    batch{i} = char(exporter.export_row(out,jsonencode(receipt)));
end
[rc,dirty] = system('git -C KIASORT status --porcelain');
assert(rc == 0 && isempty(dirty),'KIASORT checkout changed during run');
fid = fopen(fullfile(folder,'handoff.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'[%s]\n',strjoin(batch,','));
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
