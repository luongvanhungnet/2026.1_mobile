"""Generate the FP32 Conv2D control used by the Android GPU benchmark.
Requires flatbuffers and tflite==2.18.0.
"""
from pathlib import Path
import struct

import flatbuffers
import tflite as t

builder = flatbuffers.Builder(2048)


def vector(start, values, prepend):
    start(builder, len(values))
    for value in reversed(values):
        prepend(value)
    return builder.EndVector()


def tensor(name, shape, buffer_index=0):
    label = builder.CreateString(name)
    dimensions = vector(t.TensorStartShapeVector, shape, builder.PrependInt32)
    t.TensorStart(builder)
    t.TensorAddName(builder, label)
    t.TensorAddShape(builder, dimensions)
    t.TensorAddType(builder, t.TensorType.FLOAT32)
    t.TensorAddBuffer(builder, buffer_index)
    return t.TensorEnd(builder)


def constant(data):
    content = builder.CreateByteVector(data) if data else None
    t.BufferStart(builder)
    if content is not None:
        t.BufferAddData(builder, content)
    return t.BufferEnd(builder)


shape = [1, 64, 64, 4]
tensors = [tensor("input", shape), tensor("filter", [4, 3, 3, 4], 1),
           tensor("bias", [4], 2), tensor("output", shape)]
weights = [1 / 9 if input_channel == output_channel else 0
           for output_channel in range(4) for _ in range(9) for input_channel in range(4)]
buffers = [constant(b""), constant(struct.pack("<144f", *weights)), constant(bytes(16))]
t.Conv2DOptionsStart(builder)
t.Conv2DOptionsAddPadding(builder, t.Padding.SAME)
t.Conv2DOptionsAddStrideH(builder, 1)
t.Conv2DOptionsAddStrideW(builder, 1)
options = t.Conv2DOptionsEnd(builder)
inputs = vector(t.OperatorStartInputsVector, [0, 1, 2], builder.PrependInt32)
outputs = vector(t.OperatorStartOutputsVector, [3], builder.PrependInt32)
t.OperatorStart(builder)
t.OperatorAddOpcodeIndex(builder, 0)
t.OperatorAddInputs(builder, inputs)
t.OperatorAddOutputs(builder, outputs)
t.OperatorAddBuiltinOptionsType(builder, t.BuiltinOptions.Conv2DOptions)
t.OperatorAddBuiltinOptions(builder, options)
operation = t.OperatorEnd(builder)

t.OperatorCodeStart(builder)
t.OperatorCodeAddBuiltinCode(builder, t.BuiltinOperator.CONV_2D)
t.OperatorCodeAddDeprecatedBuiltinCode(builder, t.BuiltinOperator.CONV_2D)
opcode = t.OperatorCodeEnd(builder)
offset = builder.PrependUOffsetTRelative
tensors_vector = vector(t.SubGraphStartTensorsVector, tensors, offset)
graph_inputs = vector(t.SubGraphStartInputsVector, [0], builder.PrependInt32)
graph_outputs = vector(t.SubGraphStartOutputsVector, [3], builder.PrependInt32)
operators = vector(t.SubGraphStartOperatorsVector, [operation], offset)
t.SubGraphStart(builder)
t.SubGraphAddTensors(builder, tensors_vector)
t.SubGraphAddInputs(builder, graph_inputs)
t.SubGraphAddOutputs(builder, graph_outputs)
t.SubGraphAddOperators(builder, operators)
graph = t.SubGraphEnd(builder)
opcodes = vector(t.ModelStartOperatorCodesVector, [opcode], offset)
graphs = vector(t.ModelStartSubgraphsVector, [graph], offset)
buffers_vector = vector(t.ModelStartBuffersVector, buffers, offset)
description = builder.CreateString("GridRestore benchmark control: four-channel FP32 box blur")
t.ModelStart(builder)
t.ModelAddVersion(builder, 3)
t.ModelAddDescription(builder, description)
t.ModelAddOperatorCodes(builder, opcodes)
t.ModelAddSubgraphs(builder, graphs)
t.ModelAddBuffers(builder, buffers_vector)
builder.Finish(t.ModelEnd(builder), file_identifier=b"TFL3")

target = Path(__file__).resolve().parents[1] / "app/src/main/assets/benchmark/gpu_conv.tflite"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(builder.Output())

