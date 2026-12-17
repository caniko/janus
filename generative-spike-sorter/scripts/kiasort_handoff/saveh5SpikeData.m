function currentSize = saveh5SpikeData(outputFolder, sorted_out, prevSize)
% ADR-33: observe the sole 120 s sorting chunk, not the 30 sample chunks.
% The package contains a byte-identical copy of the pinned upstream writer.
proof = fullfile(fileparts(outputFolder),'writer.mat');
assert(~isfile(proof) && all(prevSize == 0),'Unexpected additional writer call');
currentSize = adr33.saveh5SpikeData(outputFolder, sorted_out, prevSize);
fields = fieldnames(sorted_out);
spike_idx = currentSize(strcmp(fields,'spike_idx'));
unifiedLabels = currentSize(strcmp(fields,'unifiedLabels'));
assert(isscalar(spike_idx) && isequal(spike_idx,unifiedLabels),'Missing or unequal writer counts');
% Preserve integer JSON tokens even for large counts returned as doubles.
spike_idx = int64(spike_idx);
unifiedLabels = int64(unifiedLabels);
save(proof,'spike_idx','unifiedLabels');
end
