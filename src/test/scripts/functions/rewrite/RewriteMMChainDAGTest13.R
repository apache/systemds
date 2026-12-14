#-------------------------------------------------------------
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
# 
#   http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
#-------------------------------------------------------------

args <- commandArgs(TRUE)
options(digits=22)
library("Matrix")

n = 6
m = 20
o = 2

A = matrix(2.0, n, m)
B = matrix(3.0, m, o)
C = matrix(4.0, o, o)
D = matrix(5.0, o, o)
M1 = matrix(3.0, o, n)
M2 = matrix(3.0, o, m)

# skip table
R = (A %*% B) %*% M1 %*% (A %*% B %*% C %*% D) %*% M2 %*% (B %*% C %*% D)

writeMM(as(R, "CsparseMatrix"), paste(args[2], "R", sep=""));
