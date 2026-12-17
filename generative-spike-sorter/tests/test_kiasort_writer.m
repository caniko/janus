function tests = test_kiasort_writer
% Run with the pinned KIASORT checkout beside run_kiasort_batch.m.
tests = functiontests(localfunctions);
end

function testMillionRows(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
kit = fullfile(root,'scripts','kiasort_handoff');
work = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
package = fullfile(work.Folder,'+adr33');
mkdir(package);
copyfile(fullfile(kit,'KIASORT','saveh5SpikeData.m'),package);
testCase.applyFixture(matlab.unittest.fixtures.PathFixture(work.Folder));
testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture(kit));
out = fullfile(work.Folder,'RES_Sorted');
mkdir(out);
n = 1000000;
sorted.spike_idx = {ones(n,1)};
sorted.unifiedLabels = {zeros(n,1)};
sizes = saveh5SpikeData(out,sorted,zeros(2,1));
testCase.verifyEqual(sizes,[n; n]);
writer = load(fullfile(work.Folder,'writer.mat'));
for name = {'spike_idx','unifiedLabels'}
    count = writer.(name{1});
    testCase.verifyEqual(count,int64(n));
    testCase.verifyEqual(jsonencode(count),'1000000');
end
end
